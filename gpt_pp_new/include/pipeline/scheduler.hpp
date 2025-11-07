#pragma once
#include <vector>

namespace pipe {

enum class StepType { Forward, Backward, Noop };

struct Step {
  StepType type;
  int microbatch; // valid iff type != Noop; else -1
};

// 1F1B (PipeDream-Flush) per-stage plan.
// Timeline length T = 2*K + S - 2. For S=2 there are no NOOPs.
std::vector<Step> make_1f1b_plan(int num_stages, int chunks, int stage_idx);

inline const char* to_cstr(StepType t) {
  switch (t) {
    case StepType::Forward:  return "FWD";
    case StepType::Backward: return "BWD";
    default:                 return "NOOP";
  }
}

} // namespace pipe
