"""Maximum native-candidate retention, followed by total model probability."""

import numpy as np
import torch

from ..contracts import NoAcceptingPathError


class RetentionWindow:
    """Reuse a prepared window's token groups; only construct this on a certificate miss."""

    def __init__(self, prepared, reserved, device):
        graph = prepared.graph
        self.edges = graph.edges
        self.cells = graph.cells
        self.terminal = graph.terminal
        members = prepared.memberships
        boundaries = np.searchsorted(members.owners, np.arange(members.groups + 1))
        self.groups = []
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            ids = np.asarray(members.tokens[lo:hi])
            ids = np.sort(ids[~np.isin(ids, reserved)])
            self.groups.append((ids, torch.as_tensor(ids, device=device)))

    def solve(self, scores, claims):
        # Only per-group winners cross the device boundary. Full-vocabulary
        # normalization is needed for the secondary probability objective.
        if scores.ndim != 2 or len(claims) != scores.shape[0]:
            raise ValueError("candidate and score horizons differ")
        h = len(claims)
        n = len(self.groups)
        claims = np.asarray(claims, dtype=np.int64)
        matched = np.zeros((h, n), dtype=np.int32)
        values = torch.full((h, n), -torch.inf, device=scores.device, dtype=scores.dtype)
        tokens = torch.full((h, n), -1, device=scores.device, dtype=torch.long)
        for g, (ids, physical) in enumerate(self.groups):
            if not len(ids):
                continue
            best, indices = scores.index_select(1, physical).max(dim=1)
            i = ids.searchsorted(claims)
            keep = (i < len(ids)) & (ids[i.clip(max=len(ids) - 1)] == claims)
            matched[:, g] = keep
            (rows,) = np.nonzero(keep)
            winning = physical[indices]
            if rows.size:
                chosen = torch.as_tensor(claims[rows], device=scores.device)
                row_ids = torch.as_tensor(rows, device=scores.device)
                best[row_ids] = scores[row_ids, chosen]
                winning[row_ids] = chosen
            values[:, g] = best
            tokens[:, g] = winning
        norm = torch.logsumexp(scores.to(torch.float64), dim=1, keepdim=True)
        if bool((torch.isnan(norm) | torch.isposinf(norm)).any()):
            raise ValueError("invalid native model scores")
        # An all -inf row has zero secondary preference, as in the original retention policy.
        probabilities = (
            (values.double() - torch.where(torch.isfinite(norm), norm, 0.0)).exp().cpu().numpy()
        )
        winner = tokens.cpu().numpy()
        return torch.as_tensor(self._witness(matched, probabilities, winner), device=scores.device)

    def _witness(self, kept, weight, tokens):
        src, group, dst = self.edges.T
        states = self.cells
        h = len(tokens)
        count = np.full(states, -1, dtype=np.int32)
        count[self.terminal] = 0
        mass = np.zeros(states, dtype=np.float64)
        path = np.empty((h, states), dtype=np.int64)
        edge_ids = np.arange(len(src), dtype=np.int64)
        for p in range(h - 1, -1, -1):
            values = np.where(
                (count[dst] >= 0) & (tokens[p, group] >= 0), count[dst] + kept[p, group], -1
            )
            count = np.full(states, -1, dtype=np.int32)
            np.maximum.at(count, src, values)
            eligible = (values >= 0) & (values == count[src])
            score = mass[dst] + weight[p, group]
            mass = np.full(states, -np.inf)
            np.maximum.at(mass, src[eligible], score[eligible])
            eligible &= score == mass[src]
            ids = tokens[p, group]
            tie = np.full(states, np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(tie, src[eligible], ids[eligible])
            eligible &= ids == tie[src]
            path[p].fill(len(src))
            np.minimum.at(path[p], src[eligible], edge_ids[eligible])
        if count[0] < 0:
            raise NoAcceptingPathError("no accepting retention witness")
        tape = np.empty(h, dtype=np.int64)
        state = 0
        for p in range(h):
            e = path[p, state]
            tape[p] = tokens[p, group[e]]
            state = dst[e]
        return tape
