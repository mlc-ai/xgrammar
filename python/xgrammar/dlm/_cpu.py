"""Max-plus, Boolean and log-sum-exp on a single native stack window."""

import numpy as np
import torch

from .algorithm import confidence_mask
from .contracts import NativeStepResult, NoAcceptingPathError


def _group_logsum(values, indices, size):
    largest = values.new_full((size,), -torch.inf)
    largest.scatter_reduce_(0, indices, values, reduce="amax")
    offsets = largest[indices]
    finite = torch.isfinite(offsets)
    totals = values.new_zeros(size)
    totals.scatter_add_(0, indices[finite], (values[finite] - offsets[finite]).exp())
    return largest + totals.log()


class CpuMap:
    def __init__(self, prepared, vocab_size, reserved=()):
        graph, members = prepared.graph, prepared.memberships
        self.device = torch.device("cpu")
        self.length, self.cells, self.groups = graph.horizon, graph.cells, members.groups
        self.vocabulary_size = vocab_size
        self.src, self.group, self.dst = torch.tensor(
            np.asarray(graph.edges, dtype=np.int64), dtype=torch.long
        ).T
        self.terminals = torch.tensor(np.asarray(graph.terminal, dtype=np.int64), dtype=torch.long)
        self.member_tokens = torch.tensor(
            np.asarray(members.tokens, dtype=np.int64), dtype=torch.long
        )
        self.member_groups = torch.tensor(
            np.asarray(members.owners, dtype=np.int64), dtype=torch.long
        )
        if reserved:
            allowed = ~torch.isin(self.member_tokens, torch.tensor(reserved))
            self.member_tokens = self.member_tokens[allowed]
            self.member_groups = self.member_groups[allowed]
        self.live_groups = torch.zeros(self.groups, dtype=torch.bool)
        self.live_groups[self.member_groups] = True

    def _support(self, token):
        supported = torch.zeros_like(self.live_groups)
        supported[self.member_groups[self.member_tokens == token]] = True
        return supported

    def certify(self, tokens, known):
        live = torch.zeros(self.cells, dtype=torch.bool)
        live[0] = True
        for token, fixed in zip(tokens.tolist(), known.tolist()):
            allowed = self._support(token) if fixed else self.live_groups
            following = torch.zeros_like(live)
            following[self.dst[live[self.src] & allowed[self.group]]] = True
            live = following
        return bool(live[self.terminals].any())

    def _weights(self, row):
        values = row[self.member_tokens]
        if not values.numel():
            return values, 0.0
        # A full path uses one token per row. Remove a large common offset
        # before adding its weight to another row or taking its log-sum-exp.
        # Include only admitted, nonreserved tokens; masked (-inf) entries
        # carry no mass. Keep the original arithmetic on ordinary model scores.
        limit = torch.finfo(torch.float32).eps / (self.length * torch.finfo(row.dtype).eps)
        peak = values.max()
        if torch.isfinite(peak) and (
            peak < -limit
            or (peak > limit and not ((values <= limit) & torch.isfinite(values)).any())
        ):
            return values - peak, peak
        return values, 0.0

    def solve(self, scores):
        # Suffix max plus the smallest viable token preserves token tie-breaking.
        scores = scores.double()
        maxima, token_ids = [], []
        for row in scores:
            values, _ = self._weights(row)
            best = row.new_full((self.groups,), -torch.inf)
            best.scatter_reduce_(0, self.member_groups, values, reduce="amax")
            candidates = torch.where(
                values == best[self.member_groups], self.member_tokens, self.vocabulary_size
            )
            chosen = torch.full((self.groups,), self.vocabulary_size, dtype=torch.long)
            chosen.scatter_reduce_(0, self.member_groups, candidates, reduce="amin")
            maxima.append(best)
            token_ids.append(chosen)
        suffix = scores.new_full((self.length + 1, self.cells), -torch.inf)
        suffix[-1, self.terminals] = 0
        for pos in range(self.length - 1, -1, -1):
            values = maxima[pos][self.group] + suffix[pos + 1, self.dst]
            suffix[pos].scatter_reduce_(0, self.src, values, reduce="amax")
        if not torch.isfinite(suffix[0, 0]):
            raise NoAcceptingPathError("no finite MAP path in this canvas")
        state = 0
        result = []
        for pos in range(self.length):
            valid = (self.src == state) & (
                maxima[pos][self.group] + suffix[pos + 1, self.dst] == suffix[pos, state]
            )
            token = torch.where(valid, token_ids[pos][self.group], self.vocabulary_size).min()
            edge = (valid & (token_ids[pos][self.group] == token)).nonzero()[0, 0]
            state = self.dst[edge]
            result.append(token)
        return torch.stack(result)

    def posterior(self, scores, tokens, current=None):
        """Sum full-path mass for the queried token at each position in log space."""
        scores = scores.double()
        masses, offsets = [], []
        for row in scores:
            weights, offset = self._weights(row)
            masses.append(_group_logsum(weights, self.member_groups, self.groups))
            offsets.append(offset)
        alpha = [scores.new_full((self.cells,), -torch.inf)]
        alpha[0][0] = 0
        for mass in masses:
            alpha.append(
                _group_logsum(alpha[-1][self.src] + mass[self.group], self.dst, self.cells)
            )
        log_z = torch.logsumexp(alpha[-1][self.terminals], 0)
        if not torch.isfinite(log_z):
            raise NoAcceptingPathError("no accepting posterior mass in this canvas")
        beta = scores.new_full((self.cells,), -torch.inf)
        beta[self.terminals] = 0
        queries = (tokens,) if current is None else (tokens, current)
        result = scores.new_empty((len(queries), self.length))
        for pos in range(self.length - 1, -1, -1):
            for index, query in enumerate(queries):
                token = query[pos]
                eligible = self._support(token)[self.group]
                paths = (
                    alpha[pos][self.src[eligible]]
                    + beta[self.dst[eligible]]
                    + (scores[pos, token] - offsets[pos])
                )
                result[index, pos] = torch.exp(torch.logsumexp(paths, 0) - log_z)
            beta = _group_logsum(masses[pos][self.group] + beta[self.dst], self.src, self.cells)
        values = result.clamp_(0, 1).float()
        return values[0] if current is None else tuple(values)

    def joint(self, scores, fixed_tokens, fixed_mask):
        conditioned = self.condition(scores, fixed_tokens, fixed_mask)
        witness = self.solve(conditioned)
        return witness, self.posterior(conditioned, witness)

    @staticmethod
    def condition(scores, fixed_tokens, fixed_mask):
        if fixed_tokens is None:
            return scores
        rows = fixed_mask.nonzero().flatten()
        if not rows.numel():
            return scores
        chosen = fixed_tokens[rows]
        if ((chosen < 0) | (chosen >= scores.shape[1])).any():
            raise ValueError("fixed token is outside the vocabulary")
        conditioned = scores.clone()
        conditioned[rows] = -torch.inf
        conditioned[rows, chosen] = 0
        return conditioned

    def step(self, scores, canvas, frozen, proposals, candidate_mask):
        candidates = candidate_mask & ~frozen
        base = torch.where(frozen, canvas, proposals)
        if (
            (canvas < 0)
            | (canvas >= self.vocabulary_size)
            | (proposals < 0)
            | (proposals >= self.vocabulary_size)
        ).any():
            raise ValueError("native canvas or proposal contains an out-of-vocabulary token")
        if not candidates.any():
            return NativeStepResult(base, candidates)
        if (torch.isnan(scores) | torch.isposinf(scores)).any():
            raise ValueError("invalid model score")
        if self.certify(base, frozen | candidates):
            return NativeStepResult(base, candidates)
        conditioned = self.condition(scores, canvas, frozen)
        witness = self.solve(conditioned)
        confidence, current = self.posterior(conditioned, witness, canvas)
        accepted = confidence_mask(confidence, frozen, candidates)
        return NativeStepResult(
            torch.where(accepted, witness, base), accepted, witness, confidence, current
        )

    submit = step
