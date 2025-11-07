#include "pipeline/scheduler.hpp"
#include <cassert>
#include <algorithm>

namespace pipe {

// Simulate dependency-respecting 1F1B with flush (single weight version).
// Prefers BWD when both BWD and FWD are available to a stage.
std::vector<Step> make_1f1b_plan(int S, int K, int s) {
  assert(S >= 1 && K >= 1 && s >= 0 && s < S);

  const int T_max = 2*K + S - 2; // known tight bound
  std::vector<std::vector<char>> fwd_done(S, std::vector<char>(K, 0));
  std::vector<std::vector<char>> bwd_done(S, std::vector<char>(K, 0));

  auto all_root_bwd_done = [&](){
    for (int m = 0; m < K; ++m) if (!bwd_done[0][m]) return false;
    return true;
  };

  int next_stage0_fwd = 0;
  std::vector<Step> timeline;
  timeline.reserve(T_max);

  for (int t = 0; t < 10*(T_max+1); ++t) { // safety cap
    std::vector<Step> act(S, Step{StepType::Noop, -1});

    for (int ss = 0; ss < S; ++ss) {
      // Try BWD first (oldest-first)
      int bwd_m = -1;
      for (int m = 0; m < K; ++m) {
        bool f_here = fwd_done[ss][m];
        bool up_b   = (ss == S-1) ? true : bwd_done[ss+1][m];
        if (f_here && up_b && !bwd_done[ss][m]) { bwd_m = m; break; }
      }
      if (bwd_m != -1) { act[ss] = {StepType::Backward, bwd_m}; continue; }

      // Else FWD (oldest-first)
      int fwd_m = -1;
      for (int m = 0; m < K; ++m) {
        if (fwd_done[ss][m]) continue;
        bool prev_f_done = (ss == 0)
          ? (m == next_stage0_fwd)
          : fwd_done[ss-1][m];
        if (prev_f_done) { fwd_m = m; break; }
      }
      if (fwd_m != -1) act[ss] = {StepType::Forward, fwd_m};
    }

    // Record for this stage
    timeline.push_back(act[s]);

    // Commit results
    for (int ss = 0; ss < S; ++ss) {
      if (act[ss].type == StepType::Forward) {
        fwd_done[ss][act[ss].microbatch] = 1;
        if (ss == 0) next_stage0_fwd = std::min(next_stage0_fwd + 1, K);
      } else if (act[ss].type == StepType::Backward) {
        bwd_done[ss][act[ss].microbatch] = 1;
      }
    }

    if (all_root_bwd_done()) break;
  }

  // Should finish within bound
  assert(!timeline.empty() && int(timeline.size()) <= T_max);
  return timeline;
}

} // namespace pipe
