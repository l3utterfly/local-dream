// sd-runtime-probe <localdream-sd-<backend>.dll> <backend>
// Loads a runtime the way Layla does (by its full path, with only its own folder and System32
// searched for what it imports) and asks it, through the runtime ABI alone, what it is and which
// devices it sees. Exit code 0 when the library is a runtime of that backend.
#include "SdCppRuntimeApi.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdio>
#include <cstring>
#include <string>

int wmain(int argc, wchar_t** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: sd-runtime-probe <library> <backend>\n");
    return 2;
  }
  std::string backend;
  for (const wchar_t* c = argv[2]; *c; ++c) backend += static_cast<char>(*c);
  const HMODULE library = LoadLibraryExW(argv[1], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!library) {
    std::fprintf(stderr, "cannot load %ls: Windows error %lu\n", argv[1], GetLastError());
    return 1;
  }
  const auto entry = reinterpret_cast<SdCppGetRuntimeApi>(GetProcAddress(library, "localdream_sd_get_api"));
  const SdCppRuntimeApi* api = entry ? entry(SDCPP_RUNTIME_ABI) : nullptr;
  if (!api || api->version != SDCPP_RUNTIME_ABI || api->size != sizeof(SdCppRuntimeApi) || !api->backend ||
      backend != api->backend) {
    std::fprintf(stderr, "%ls is not a %s runtime of ABI %u\n", argv[1], backend.c_str(), SDCPP_RUNTIME_ABI);
    return 1;
  }
  void* engine = nullptr;
  char* error = nullptr;
  if (api->create(&engine, &error) != 0) {
    std::fprintf(stderr, "create failed: %s\n", error ? error : "?");
    return 1;
  }
  int status = 0;
  const std::string options = "{\"backend\":\"" + backend + "\"}";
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
