// sd-runtime-probe <liblocaldream-sd-<backend>.so> <backend>
// Loads a runtime the way Layla does (by its full path, its names kept to itself) and asks it,
// through the runtime ABI alone, what it is and which devices it sees. Exit code 0 when the
// library is a runtime of that backend; a GPU runtime on a machine without its GPU still answers,
// with the CPU device it schedules on.
#include "SdCppRuntimeApi.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: sd-runtime-probe <library> <backend>\n");
    return 2;
  }
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::fprintf(stderr, "cannot load %s: %s\n", argv[1], dlerror());
    return 1;
  }
  const auto entry = reinterpret_cast<SdCppGetRuntimeApi>(dlsym(library, "localdream_sd_get_api"));
  const SdCppRuntimeApi* api = entry ? entry(SDCPP_RUNTIME_ABI) : nullptr;
  if (!api || api->version != SDCPP_RUNTIME_ABI || api->size != sizeof(SdCppRuntimeApi) || !api->backend ||
      std::strcmp(api->backend, argv[2]) != 0) {
    std::fprintf(stderr, "%s is not a %s runtime of ABI %u\n", argv[1], argv[2], SDCPP_RUNTIME_ABI);
    return 1;
  }
  void* engine = nullptr;
  char* error = nullptr;
  if (api->create(&engine, &error) != 0) {
    std::fprintf(stderr, "create failed: %s\n", error ? error : "?");
    return 1;
  }
  int status = 0;
  const std::string options = std::string("{\"backend\":\"") + argv[2] + "\"}";
  for (const char* operation : {"get_system_info", "list_devices"}) {
    char* result = nullptr;
    error = nullptr;
    const auto ignore = [](void*, const char*) noexcept -> int { return 0; };
    if (api->invoke(engine, operation, "", options.c_str(), "", ignore, nullptr, &result, &error) != 0) {
      std::fprintf(stderr, "%s failed: %s\n", operation, error ? error : "?");
      status = 1;
    } else {
      std::printf("%s: %s\n", operation, result);
    }
    api->free_string(result);
    api->free_string(error);
  }
  api->destroy(engine);
  return status;
}
