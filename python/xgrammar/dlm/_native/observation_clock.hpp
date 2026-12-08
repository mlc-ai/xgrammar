#pragma once
#include <chrono>

namespace xgrammar::dlm {
using ObservationClock = std::chrono::steady_clock;
inline ObservationClock::time_point ObservationTime() { return {}; }
}  // namespace xgrammar::dlm
