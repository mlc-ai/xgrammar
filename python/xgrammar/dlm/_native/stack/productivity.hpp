#include "completion_certificate.hpp"
// Structural return summaries and an atomic-token cover certificate. With env
// guards these summaries are only a necessary condition; Session additionally
// proves completion against the actual env using an isolated witness search.
struct ReturnSummary {
  int64_t delta = 0, need = int64_t(INF);
  bool known() const { return need != int64_t(INF); }
};
ReturnSummary compose_return(ReturnSummary a, ReturnSummary b) {
  if (!a.known() || !b.known()) return {};
  return {a.delta + b.delta, std::max(a.need, b.need - a.delta)};
}
struct Productivity {
  std::shared_ptr<const CompletionCertificates> env_completion;
  bool valid = false;
  U alphabet = 0;
  std::string reason = "not prepared";
  std::vector<ReturnSummary> pc;
  std::vector<uint8_t> phase;
  double cold_ms = 0;
  uint64_t work = 0;
};
Productivity derive_productivity(const Program& p, const Vocabulary& v) {
  auto begin = xgrammar::dlm::ObservationTime();
  Productivity out;
  const U n = p.nodes.size();
  auto finish = [&](const char* reason) {
    if (out.valid && !p.specs.empty())
      out.env_completion = std::make_shared<const CompletionCertificates>(p);
    out.reason = reason;
    out.cold_ms = ms(begin);
    return std::move(out);
  };
  // Every suffix must have one net depth change. Alternatives may have
  // different minimum depths, which are handled by the second fixed point.
  std::vector<std::vector<std::pair<U, I>>> reverse(n);
  std::vector<std::array<U, 3>> calls;
  std::vector<std::vector<U>> callers(n);
  for (U s = 0; s < n; ++s) {
    const auto& node = p.nodes[s];
    for (U x : node.eps) reverse[x].emplace_back(s, 0);
    for (const auto& choice : node.choices) reverse[choice.first].emplace_back(s, 0);
    for (const auto& [byte, row] : node.bytes) {
      (void)byte;
      for (auto [x, d] : row) reverse[x].emplace_back(s, d);
    }
    for (auto [child, ret] : node.calls) {
      U id = calls.size();
      calls.push_back({s, child, ret});
      callers[child].push_back(id);
      if (child != ret) callers[ret].push_back(id);
    }
  }
  std::vector<uint8_t> known(n);
  out.pc.resize(n);
  std::deque<U> queue;
  bool conflict = false;
  constexpr int64_t limit = int64_t(1) << 30;
  auto assign = [&](U x, int64_t delta) {
    if (delta < -limit || delta > limit) {
      conflict = true;
      return;
    }
    if (known[x]) {
      if (out.pc[x].delta != delta) conflict = true;
      return;
    }
    known[x] = 1;
    out.pc[x].delta = delta;
    queue.push_back(x);
  };
  for (U x = 0; x < n; ++x)
    if (p.nodes[x].accept) assign(x, 0);
  while (!queue.empty() && !conflict) {
    U x = queue.front();
    queue.pop_front();
    for (auto [s, d] : reverse[x]) {
      ++out.work;
      assign(s, out.pc[x].delta + d);
    }
    for (U id : callers[x]) {
      ++out.work;
      auto [s, a, b] = calls[id];
      if (known[a] && known[b]) assign(s, out.pc[a].delta + out.pc[b].delta);
    }
  }
  if (conflict) return finish("nonuniform or excessive return depth delta");
  // Least required incoming depth among all terminating derivations. Fixed
  // delta makes sequential composition exact even across recursive calls.
  auto relax = [&](U x, int64_t need) {
    if (need < out.pc[x].need) {
      out.pc[x].need = need;
      queue.push_back(x);
    }
  };
  for (U x = 0; x < n; ++x)
    if (p.nodes[x].accept) relax(x, 0);
  while (!queue.empty()) {
    U x = queue.front();
    queue.pop_front();
    if (++out.work > 8000000) return finish("return summary work cap");
    for (auto [s, d] : reverse[x]) relax(s, std::max(int64_t(0), out.pc[x].need - d));
    for (U id : callers[x]) {
      auto [s, a, b] = calls[id];
      if (out.pc[a].known() && out.pc[b].known())
        relax(s, compose_return(out.pc[a], out.pc[b]).need);
    }
  }
  // Byte productivity equals token productivity only if a token sequence can
  // realize each atomic symbol. Never infer this from grammar reachability.
  bool raw = true;
  for (const auto& node : p.nodes)
    for (const auto& edge : node.bytes)
      if (!v.atomic_bytes[edge.first]) raw = false;
  out.phase.assign(n, 0);
  if (raw) {
    out.valid = true;
    out.alphabet = 1;
    return finish(
        p.specs.empty() ? "single-byte token cover"
                        : "single-byte token cover; guarded env witness required"
    );
  }
  if (!v.pair_aligned) return finish("no complete atomic token cover");
  // JSON/EOS encoding is (0, byte) / (1, control). Calls and returns must be
  // aligned at codeword boundaries; payload nodes have no epsilon actions.
  out.phase.assign(n, 255);
  std::deque<U> pending;
  bool bad = false;
  auto phase = [&](U x, uint8_t value) {
    if (out.phase[x] == 255) {
      out.phase[x] = value;
      pending.push_back(x);
    } else if (out.phase[x] != value)
      bad = true;
  };
  phase(p.root, 0);
  for (U x = 0; x < n; ++x) {
    const auto& node = p.nodes[x];
    if (node.accept || !node.eps.empty() || !node.calls.empty() || !node.choices.empty())
      phase(x, 0);
    for (auto [child, ret] : node.calls) {
      phase(child, 0);
      phase(ret, 0);
    }
  }
  while (!pending.empty() && !bad) {
    U x = pending.front();
    pending.pop_front();
    const auto& node = p.nodes[x];
    uint8_t ph = out.phase[x];
    if (ph && (node.accept || !node.eps.empty() || !node.calls.empty() || !node.choices.empty())) {
      bad = true;
      break;
    }
    for (U y : node.eps) phase(y, 0);
    for (const auto& choice : node.choices) phase(choice.first, 0);
    for (const auto& [byte, row] : node.bytes) {
      if (!ph && byte > 1) {
        bad = true;
        break;
      }
      if (ph && !v.atomic_pairs[ph - 1][byte]) {
        bad = true;
        break;
      }
      for (auto [y, d] : row) {
        if (!ph && d) {
          bad = true;
          break;
        }
        phase(y, ph ? 0 : uint8_t(byte + 1));
      }
    }
  }
  if (bad) return finish("unaligned RTN or missing encoded atomic token");
  // Unreachable components can stay untyped; a queried PC is checked at bind.
  out.valid = true;
  out.alphabet = 2;
  return finish(
      p.specs.empty() ? "aligned two-byte token cover"
                      : "aligned two-byte token cover; guarded env witness required"
  );
}
