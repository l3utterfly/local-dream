#include "SdCppRuntimeApi.h"
#include "SdCppEngine.h"
#include <json.hpp>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <exception>
#include <stdexcept>
#ifdef LOCALDREAM_SDCPP_HTP
#include "DitBudget.h"
#include "ggml-backend.h"
#include <cstdint>
#include <fstream>
#include <optional>
#endif
#ifdef LOCALDREAM_SDCPP_METAL
#include "SdCppMetalBudget.h"
#include <os/proc.h>
#include <sys/sysctl.h>
#include <cstdint>
#endif

using localdream::sdcpp::Engine;
using Json = nlohmann::json;

#ifdef LOCALDREAM_SDCPP_HTP
static int htp_arch() {
  if (const char* forced = std::getenv("GGML_HEXAGON_ARCH"); forced && forced[0])
    return std::atoi(forced[0] == 'v' || forced[0] == 'V' ? forced + 1 : forced);
  constexpr int kCdspDomain = 3;
  // The HTP backend is a separate DSO; prepare-dit-backends.py exposes its
  // driver's arch query through the registry, as for DitEngine.
  ggml_backend_load_all();
  const auto reg = ggml_backend_reg_by_name("HTP");
  if (!reg) return 0;
  const auto get_arch = reinterpret_cast<int (*)(int, int*)>(
      ggml_backend_reg_get_proc_address(reg, "dit_htpdrv_get_arch"));
  int arch = 0;
  if (!get_arch || get_arch(kCdspDomain, &arch) != 0) return 0;
  return arch;
}

static std::optional<uint64_t> mem_available_bytes() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key, unit;
  uint64_t kib = 0;
  while (meminfo >> key >> kib >> unit) {
    if (key == "MemAvailable:") {
      if (unit != "kB" || kib > UINT64_MAX / 1024) return std::nullopt;
      return kib * 1024;
    }
  }
  return std::nullopt;
}

// Without max_vram sd.cpp maps every component on HTP at once (a 1024px Krea 2
// Turbo + LoRA needs ~8 GiB of DMA-BUF), which Android kills when the app UI is
// also resident. Use DitEngine's managed budget; DIT_MAX_VRAM=whole opts out.
// The Klein cap only differs below v79 or without MemAvailable, and imported
// Klein models need packages that are limited to v79+.
static std::string managed_htp_budget() {
  if (const char* forced = std::getenv("DIT_MAX_VRAM"); forced && forced[0])
    return std::strcmp(forced, "whole") == 0 ? "" : forced;
  dit_budget::Inputs budget;
  budget.htp_arch = htp_arch();
  budget.mem_available = mem_available_bytes();
  try {
    return "HTP0=" + dit_budget::htp_budget_gib(budget);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(std::string("ERR_SDCPP_MEMORY: ") + error.what());
  }
}
#endif

static char* copy_string(const char* text) noexcept {
  const auto size = std::strlen(text) + 1;
  auto result = static_cast<char*>(std::malloc(size));
  if (result) std::memcpy(result, text, size);
  return result;
}

template<class F> static int guarded(char** error, F&& call) noexcept {
  if (error) *error = nullptr;
  try { call(); return 0; }
  catch (const std::exception& exception) { if (error) *error = copy_string(exception.what()); }
  catch (...) { if (error) *error = copy_string("ERR_SDCPP: Unknown runtime error"); }
  return 1;
}

static int create_engine(void** engine, char** error) noexcept {
  *engine = nullptr;
  return guarded(error, [&] { *engine = new Engine(); });
}
static void destroy_engine(void* engine) noexcept { delete static_cast<Engine*>(engine); }

static std::string normalized(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  value = value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
  for (auto& ch : value) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return value;
}

static bool concrete_device(const std::string& device, const std::string& backend) {
  if (device == "cpu") return true;
  const std::string prefix = backend == "vulkan" ? "vulkan" : backend == "cpu" ? "" : backend == "htp" ? "htp"
                           : backend == "metal" ? "mtl" : "cuda";
  if (prefix.empty() || device.compare(0, prefix.size(), prefix) != 0 || device.size() == prefix.size()) return false;
  for (size_t i = prefix.size(); i < device.size(); ++i) if (!std::isdigit(static_cast<unsigned char>(device[i]))) return false;
  return true;
}

static std::string device_options(const char* operation, const char* options) {
  const std::string op(operation);
  if (op != "load_model" && op != "load_upscaler" && op != "load_adetailer") return options;
  auto json = Json::parse(options);
  const std::string backend = SDCPP_RUNTIME_BACKEND;
  const std::string device = backend == "cpu" ? "CPU" : backend == "vulkan" ? "Vulkan0" : backend == "htp" ? "HTP0"
                           : backend == "metal" ? "MTL0" : "CUDA0";
  auto assignment = normalized(json.value("runtimeBackend", std::string{}));
  if (assignment.empty()) assignment = device;
  // Component-only assignments otherwise leave sd.cpp's automatic CPU fallback enabled.
  bool has_default = false;
  size_t start = 0;
  while (start < assignment.size()) {
    auto end = assignment.find(',', start);
    auto part = assignment.substr(start, end == std::string::npos ? end : end - start);
    auto equal = part.find('=');
    auto key = equal == std::string::npos ? "" : normalized(part.substr(0, equal));
    if (equal == std::string::npos || key == "default" || key == "all" || key == "*") has_default = true;
    auto value = normalized(equal == std::string::npos ? part : part.substr(equal + 1));
    size_t device_start = 0;
    do {
      auto device_end = value.find('&', device_start);
      auto selected = normalized(value.substr(device_start, device_end == std::string::npos ? device_end : device_end - device_start));
      if (!concrete_device(selected, backend))
        throw std::runtime_error("ERR_SDCPP_BACKEND: Choose CPU or a concrete device in the " + backend + " runtime");
      if (device_end == std::string::npos) break;
      device_start = device_end + 1;
    } while (device_start <= value.size());
    if (end == std::string::npos) break;
    start = end + 1;
  }
  json["runtimeBackend"] = has_default ? assignment : device + "," + assignment;
#ifdef LOCALDREAM_SDCPP_HTP
  if (!json.contains("paramsBackend")) json["paramsBackend"] = "all=disk";
  if (!json.contains("threads")) json["threads"] = 4;
  if (!json.contains("flashAttention")) json["flashAttention"] = true;
  if (!json.contains("diffusionFlashAttention")) json["diffusionFlashAttention"] = true;
  if (!json.contains("vaeConvDirect")) json["vaeConvDirect"] = true;
  if (json["runtimeBackend"].get<std::string>().find("htp") != std::string::npos ||
      json["runtimeBackend"].get<std::string>().find("HTP") != std::string::npos) {
    if (!json["vaeConvDirect"].get<bool>())
      throw std::runtime_error("ERR_SDCPP_BACKEND: HTP requires vaeConvDirect=true");
    if (op == "load_model" && !json.contains("maxVram")) {
      const auto budget = managed_htp_budget();
      if (!budget.empty()) json["maxVram"] = budget;
    }
  }
#endif
#ifdef LOCALDREAM_SDCPP_METAL
  // One managed budget for weights and compute: min(half of physical memory, what this
  // process can still allocate). Weights stream from disk past it; auto-fit would otherwise
  // keep them in "CPU RAM", which is the same memory under the same iOS limit.
  if (op == "load_model" && !json.contains("maxVram") && !json.contains("paramsBackend")) {
    uint64_t physical = 0;
    size_t size = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &size, nullptr, 0) != 0 || physical == 0)
      throw std::runtime_error("ERR_SDCPP_MEMORY: Cannot read the device memory size");
    const auto budget = localdream::sdcpp::metal_budget::budget_bytes(
        physical, static_cast<uint64_t>(os_proc_available_memory()));
    json["maxVram"] = "MTL0=" + localdream::sdcpp::metal_budget::gib(budget);
    json["paramsBackend"] = "all=disk";
  }
#endif
  return json.dump();
}

static int invoke_engine(void* engine, const char* operation, const char* handle,
    const char* options, const char* other_handle, SdCppEventCallback events,
    void* user, char** result, char** error) noexcept {
  *result = nullptr;
  return guarded(error, [&] {
    const auto settings = device_options(operation, options);
    const auto json = static_cast<Engine*>(engine)->invoke(operation, handle, settings,
      [events, user](const std::string& event) {
        if (events && events(user, event.c_str()) != 0)
          throw std::runtime_error("ERR_SDCPP_EVENT: Event delivery failed");
      }, other_handle);
    *result = copy_string(json.c_str());
    if (!*result) throw std::bad_alloc();
  });
}
static int cancel_engine(void* engine, const char* handle, const char* mode, char** error) noexcept {
  return guarded(error, [&] { static_cast<Engine*>(engine)->cancel(handle, mode); });
}
static void free_string(char* value) noexcept { std::free(value); }

#ifdef _WIN32
#define SDCPP_EXPORT __declspec(dllexport)
#else
#define SDCPP_EXPORT __attribute__((visibility("default")))
#endif
extern "C" SDCPP_EXPORT const SdCppRuntimeApi* localdream_sd_get_api(uint32_t version) noexcept {
  static const SdCppRuntimeApi api{SDCPP_RUNTIME_ABI, sizeof(SdCppRuntimeApi), SDCPP_RUNTIME_BACKEND,
    create_engine, destroy_engine, invoke_engine, cancel_engine, free_string};
  return version == SDCPP_RUNTIME_ABI ? &api : nullptr;
}
