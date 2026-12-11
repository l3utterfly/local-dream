# One stable-diffusion.cpp runtime for Linux: liblocaldream-sd-<backend>.so, with sd.cpp and ggml
# inside and one name exported (localdream_sd_get_api). Layla's Linux app loads it from the Local
# Dream mini-app's pack. Built by .github/workflows/layla-sd-linux-runtime.yml, one job a backend,
# and by hand:
#
#   cmake -S layla/sdcpp-runtime/linux -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDCPP_BACKEND=cpu
#   cmake --build build/cpu --target local_dream_sd_runtime
#   cmake --install build/cpu --prefix build/package --component LocalDreamSdCpp
#
# The Windows runtimes are built from the same sources by Layla's own recipe.
cmake_minimum_required(VERSION 3.24...4.3)
project(local_dream_sd_cpp LANGUAGES C CXX)

set(SDCPP_BACKEND cpu CACHE STRING "Runtime backend: cpu, vulkan, cuda12, cuda13")
set_property(CACHE SDCPP_BACKEND PROPERTY STRINGS cpu vulkan cuda12 cuda13)
# Build-time parallelism only: nvcc compiles each file's GPU architectures concurrently.
set(SDCPP_NVCC_THREADS 1 CACHE STRING "Concurrent nvcc architecture compiles per CUDA file (0 = all)")
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "This builds the Linux x64 runtimes")
endif()
if(NOT SDCPP_BACKEND MATCHES "^(cpu|vulkan|cuda12|cuda13)$")
  message(FATAL_ERROR "Unsupported SDCPP_BACKEND=${SDCPP_BACKEND}")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Legacy dependencies")
# The only sd.cpp checkout: the one this repository pins for its Android DiT engine.
get_filename_component(RUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(REPOSITORY_ROOT "${RUNTIME_ROOT}/../.." ABSOLUTE)
set(SD_ROOT "${REPOSITORY_ROOT}/app/src/main/cpp/3rdparty/stable-diffusion.cpp")
if(NOT EXISTS "${SD_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR "sd.cpp is missing: git submodule update --init app/src/main/cpp/3rdparty/stable-diffusion.cpp")
endif()
if(NOT EXISTS "${SD_ROOT}/ggml/CMakeLists.txt" OR NOT EXISTS "${SD_ROOT}/thirdparty/libwebp/CMakeLists.txt")
  message(FATAL_ERROR "Initialize sd.cpp's pinned dependencies: git -C ${SD_ROOT} submodule update --init ggml thirdparty/libwebp")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Private static dependencies" FORCE)
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_GGML_LIB OFF CACHE BOOL "" FORCE)
set(SD_USE_UPSTREAM_GGML OFF CACHE BOOL "Patched sd.cpp GGML ABI" FORCE)
set(SD_USE_SYSTEM_GGML OFF CACHE BOOL "" FORCE)
set(SD_WEBP ON CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(SD_CUDA OFF CACHE BOOL "" FORCE)
set(SD_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "No backend plugin discovery" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Distributable binary" FORCE)
set(GGML_CPU ON CACHE BOOL "CPU kernels also support GPU operation scheduling" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "No additional OpenMP runtime" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# The same portable CPU baseline as the Windows runtimes; the GPU runtimes' CPU kernels need it too.
foreach(feature SSE42 AVX AVX2 AVX_VNNI BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16)
  set(GGML_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
if(SDCPP_BACKEND MATCHES "^cuda")
  if(NOT DEFINED CUDAToolkit_ROOT OR NOT DEFINED CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA builds require explicit CUDAToolkit_ROOT and CMAKE_CUDA_COMPILER")
  endif()
  set(SD_CUDA ON CACHE BOOL "" FORCE)
  # cuBLAS and cudart stay shared libraries: the runtime is packed without them, and the app's
  # installer supplies them once for every GPU module (LAYLA_CUDA12_RUNTIME_DIR / _CUDA13_).
  set(GGML_STATIC OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(SDCPP_BACKEND STREQUAL "cuda12")
      set(CMAKE_CUDA_ARCHITECTURES "61-real;70-real;75-real;80-real;86-real;89-real;90-real;120a-real;121a-real" CACHE STRING "CUDA GPU coverage")
    else()
      set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;120a-real;121a-real" CACHE STRING "CUDA GPU coverage")
    endif()
  endif()
elseif(SDCPP_BACKEND STREQUAL "vulkan")
  set(SD_VULKAN ON CACHE BOOL "" FORCE)
endif()
add_subdirectory("${SD_ROOT}" "sd" EXCLUDE_FROM_ALL)
if(SDCPP_BACKEND MATCHES "^cuda")
  if((SDCPP_BACKEND STREQUAL "cuda12" AND (CUDAToolkit_VERSION VERSION_LESS 12 OR NOT CUDAToolkit_VERSION VERSION_LESS 13))
      OR (SDCPP_BACKEND STREQUAL "cuda13" AND (CUDAToolkit_VERSION VERSION_LESS 13 OR NOT CUDAToolkit_VERSION VERSION_LESS 14)))
    message(FATAL_ERROR "${SDCPP_BACKEND} selected an incompatible toolkit: ${CUDAToolkit_VERSION}")
  endif()
  if(NOT SDCPP_NVCC_THREADS EQUAL 1)
    target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--threads=${SDCPP_NVCC_THREADS}>")
  endif()
endif()
add_library(local_dream_sd_runtime SHARED
  "${RUNTIME_ROOT}/SdCppEngine.cpp" "${RUNTIME_ROOT}/SdCppRuntimeExports.cpp"
  "${SD_ROOT}/examples/common/media_io.cpp"
  "${SD_ROOT}/examples/common/media_metadata.cpp"
  "${SD_ROOT}/examples/common/generation_metadata.cpp"
  "${SD_ROOT}/examples/common/log.cpp"
  "${SD_ROOT}/examples/cli/image_metadata.cpp")
set_target_properties(local_dream_sd_runtime PROPERTIES OUTPUT_NAME "localdream-sd-${SDCPP_BACKEND}")
target_include_directories(local_dream_sd_runtime PRIVATE
  "${RUNTIME_ROOT}" "${SD_ROOT}/examples" "${SD_ROOT}/thirdparty"
  # GenerationProgress.h, shared with the Android DiT pipeline.
  "${REPOSITORY_ROOT}/app/src/main/cpp/include")
target_compile_definitions(local_dream_sd_runtime PRIVATE
  SDCPP_RUNTIME_BACKEND="${SDCPP_BACKEND}" SD_USE_WEBP GGML_MAX_NAME=160)
target_link_libraries(local_dream_sd_runtime PRIVATE stable-diffusion webp libwebpmux)
# The entry point alone is exported. Everything else stays in the library, so that two runtimes,
# and llama.cpp's ggml in the app, never bind to each other's names.
target_link_options(local_dream_sd_runtime PRIVATE
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map" "LINKER:--gc-sections" "LINKER:-z,defs")
set_target_properties(local_dream_sd_runtime PROPERTIES LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
# The checkout can belong to another user (a Windows drive seen from WSL), which git refuses
# to read without being told it is safe.
execute_process(COMMAND git -c safe.directory=* rev-parse HEAD WORKING_DIRECTORY "${SD_ROOT}"
  OUTPUT_VARIABLE SDCPP_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND git -c safe.directory=* rev-parse HEAD WORKING_DIRECTORY "${SD_ROOT}/ggml"
  OUTPUT_VARIABLE SDCPP_GGML_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
configure_file("${RUNTIME_ROOT}/runtime.json.in" runtime.json @ONLY)
install(TARGETS local_dream_sd_runtime LIBRARY DESTINATION "${SDCPP_BACKEND}" COMPONENT LocalDreamSdCpp)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/runtime.json" DESTINATION "${SDCPP_BACKEND}" COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/LICENSE" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME sd.cpp.txt COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/ggml/LICENSE" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME ggml.txt COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/thirdparty/libwebp/COPYING" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME webp.txt COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/thirdparty/oniguruma/COPYING" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME oniguruma.txt COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/thirdparty/utf8proc/LICENSE.md" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME utf8proc.txt COMPONENT LocalDreamSdCpp)
install(FILES "${SD_ROOT}/thirdparty/LICENSE.darts_clone.txt" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME darts_clone.txt COMPONENT LocalDreamSdCpp)
# These embedded dependencies carry their notices inside their headers.
install(FILES "${SD_ROOT}/thirdparty/miniz.h" "${SD_ROOT}/thirdparty/zip.h"
  "${SD_ROOT}/thirdparty/stb_image.h" "${SD_ROOT}/thirdparty/stb_image_write.h"
  "${SD_ROOT}/thirdparty/stb_image_resize.h" "${SD_ROOT}/thirdparty/json.hpp"
  DESTINATION "${SDCPP_BACKEND}/licenses/headers" COMPONENT LocalDreamSdCpp)
if(SDCPP_BACKEND MATCHES "^cuda")
  # The runtime links cudart, cuBLAS and cuBLASLt without carrying them; their licence travels
  # with whatever supplies them.
  if(EXISTS "${CUDAToolkit_ROOT}/EULA.txt")
    install(FILES "${CUDAToolkit_ROOT}/EULA.txt" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME cuda.txt COMPONENT LocalDreamSdCpp)
  endif()
endif()
# A check that the built library is a runtime: it is loaded as the app loads it, and asked for
# its devices through the runtime's own ABI.
option(SDCPP_BUILD_PROBE "Build the runtime probe" OFF)
if(SDCPP_BUILD_PROBE)
  add_executable(sd-runtime-probe probe.cpp)
  target_include_directories(sd-runtime-probe PRIVATE "${RUNTIME_ROOT}")
  target_link_libraries(sd-runtime-probe PRIVATE ${CMAKE_DL_LIBS})
endif()
