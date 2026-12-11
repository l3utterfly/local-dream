// Metal memory budget for an iOS sd.cpp context (stable-diffusion.cpp's max_vram).
//
// The GPU shares physical memory with the rest of the app, and iOS terminates a
// process that crosses its memory limit. sd.cpp's own auto-fit sizes its CPU
// fallback from system-wide free memory, which on iOS is the same memory and is
// not what the per-process limit enforces. The runtime therefore pins one
// budget: at most half of physical memory, and never more than this process can
// still allocate.
#pragma once

#include <cstdint>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace localdream::sdcpp::metal_budget {

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * kMiB;
// Below this, no DiT package can run even fully segmented.
constexpr uint64_t kMinimumBudget = kGiB;

// physical: total device memory. available: what this process can still allocate
// (os_proc_available_memory on iOS, where 0 means the process is at its limit),
// or nullopt where no per-process limit applies.
inline uint64_t budget_bytes(uint64_t physical, std::optional<uint64_t> available) {
  uint64_t budget = physical / 2;
  if (available && *available < budget) budget = *available;
  budget = budget / kMiB * kMiB;  // round down so GiB serialization never exceeds it
  if (budget < kMinimumBudget)
    throw std::runtime_error("ERR_SDCPP_MEMORY: Not enough free memory for image generation (" +
                             std::to_string(budget / kMiB) + " MiB available)");
  return budget;
}

inline std::string gib(uint64_t bytes) {
  std::ostringstream text;
  text.imbue(std::locale::classic());
  text << std::fixed << std::setprecision(10) << static_cast<double>(bytes) / kGiB;
  return text.str();
}

} // namespace localdream::sdcpp::metal_budget
