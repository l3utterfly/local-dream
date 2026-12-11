#pragma once

#include <stdint.h>

// Only C types cross this boundary. Each DLL owns its buffers and resources.
typedef int (*SdCppEventCallback)(void* user, const char* json);

struct SdCppRuntimeApi {
  uint32_t version;
  uint32_t size;
  const char* backend;
  int (*create)(void** engine, char** error);
  void (*destroy)(void* engine);
  int (*invoke)(void* engine, const char* operation, const char* handle,
                const char* options, const char* other_handle,
                SdCppEventCallback events, void* user, char** result, char** error);
  int (*cancel)(void* engine, const char* handle, const char* mode, char** error);
  void (*free_string)(char* value);
};

constexpr uint32_t SDCPP_RUNTIME_ABI = 1;
using SdCppGetRuntimeApi = const SdCppRuntimeApi* (*)(uint32_t version);
