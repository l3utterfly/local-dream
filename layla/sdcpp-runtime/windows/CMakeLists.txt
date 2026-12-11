# One stable-diffusion.cpp runtime for Windows: localdream-sd-<backend>.dll, with sd.cpp and ggml
# inside and one name exported (localdream_sd_get_api). Layla's Windows app loads it from the Local
# Dream mini-app's pack. Built by .github/workflows/layla-sd-windows-runtime.yml, one job a
# backend, and by Layla's scripts/build-sdcpp-windows.ps1 (through its windows/CMakeLists.txt,
# which adds its own test tools). From an MSVC x64 prompt:
#
#   cmake -S layla/sdcpp-runtime/windows -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDCPP_BACKEND=cpu
#   cmake --build build/cpu --target local_dream_sd_runtime
#   cmake --install build/cpu --prefix build/package --component LocalDreamSdCpp
cmake_minimum_required(VERSION 3.24...4.3)
project(local_dream_sd_cpp LANGUAGES C CXX)

set(SDCPP_BACKEND cpu CACHE STRING "Runtime backend: cpu, vulkan, cuda12, cuda13")
set_property(CACHE SDCPP_BACKEND PROPERTY STRINGS cpu vulkan cuda12 cuda13)
# Build-time parallelism only: nvcc compiles each file's GPU architectures concurrently.
set(SDCPP_NVCC_THREADS 1 CACHE STRING "Concurrent nvcc architecture compiles per CUDA file (0 = all)")
if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT MSVC)
  message(FATAL_ERROR "The sdCpp runtime recipe requires Windows x64 and MSVC")
endif()
if(NOT SDCPP_BACKEND MATCHES "^(cpu|vulkan|cuda12|cuda13)$")
  message(FATAL_ERROR "Unsupported SDCPP_BACKEND=${SDCPP_BACKEND}")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Legacy dependencies")
# The only sd.cpp checkout: the one this repository pins for its Android DiT engine.
get_filename_component(SDCPP_RUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(REPOSITORY_ROOT "${SDCPP_RUNTIME_ROOT}/../.." ABSOLUTE)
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
# A portable CPU baseline is also required by the GPU runtimes' CPU kernels.
foreach(feature SSE42 AVX AVX2 AVX_VNNI BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16)
  set(GGML_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
if(SDCPP_BACKEND MATCHES "^cuda")
  if(NOT DEFINED CUDAToolkit_ROOT OR NOT DEFINED CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA builds require explicit CUDAToolkit_ROOT and CMAKE_CUDA_COMPILER")
  endif()
  file(TO_CMAKE_PATH "${CUDAToolkit_ROOT}" CUDAToolkit_ROOT)
  set(SD_CUDA ON CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "Static cudart; Windows cuBLAS remains dynamic" FORCE)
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
  if(NOT SDCPP_NVCC_THREADS MATCHES "^[0-9]+$")
    message(FATAL_ERROR "SDCPP_NVCC_THREADS must be a non-negative integer")
  endif()
  if(NOT SDCPP_NVCC_THREADS EQUAL 1)
    target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--threads=${SDCPP_NVCC_THREADS}>")
  endif()
endif()
add_library(local_dream_sd_runtime SHARED
  "${SDCPP_RUNTIME_ROOT}/SdCppEngine.cpp" "${SDCPP_RUNTIME_ROOT}/SdCppRuntimeExports.cpp"
  "${SD_ROOT}/examples/common/media_io.cpp"
  "${SD_ROOT}/examples/common/media_metadata.cpp"
  "${SD_ROOT}/examples/common/generation_metadata.cpp"
  "${SD_ROOT}/examples/common/log.cpp"
  "${SD_ROOT}/examples/cli/image_metadata.cpp")
set_target_properties(local_dream_sd_runtime PROPERTIES OUTPUT_NAME "localdream-sd-${SDCPP_BACKEND}")
target_include_directories(local_dream_sd_runtime PRIVATE
  "${SDCPP_RUNTIME_ROOT}" "${SD_ROOT}/examples" "${SD_ROOT}/thirdparty"
  # GenerationProgress.h, shared with the Android DiT pipeline.
  "${REPOSITORY_ROOT}/app/src/main/cpp/include")
target_compile_definitions(local_dream_sd_runtime PRIVATE
  SDCPP_RUNTIME_BACKEND="${SDCPP_BACKEND}" SD_USE_WEBP GGML_MAX_NAME=160 _CRT_SECURE_NO_WARNINGS)
target_compile_options(local_dream_sd_runtime PRIVATE /utf-8 /bigobj /EHsc)
target_link_libraries(local_dream_sd_runtime PRIVATE stable-diffusion webp libwebpmux)
execute_process(COMMAND git -c safe.directory=* rev-parse HEAD WORKING_DIRECTORY "${SD_ROOT}"
  OUTPUT_VARIABLE SDCPP_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND git -c safe.directory=* rev-parse HEAD WORKING_DIRECTORY "${SD_ROOT}/ggml"
  OUTPUT_VARIABLE SDCPP_GGML_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
configure_file("${SDCPP_RUNTIME_ROOT}/runtime.json.in" runtime.json @ONLY)
install(TARGETS local_dream_sd_runtime RUNTIME DESTINATION "${SDCPP_BACKEND}" COMPONENT LocalDreamSdCpp)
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
# cuBLAS beside a CUDA runtime, for a build that is run where it was made (Layla's native tests).
# Layla ships the runtime without it: its installer supplies cuBLAS and cudart once for every GPU
# module, and CI turns this off.
option(SDCPP_INSTALL_CUDA_LIBRARIES "Install cuBLAS beside a CUDA runtime" ON)
if(SDCPP_BACKEND MATCHES "^cuda" AND SDCPP_INSTALL_CUDA_LIBRARIES)
  # Never package nvcuda.dll: it belongs to the installed NVIDIA driver.
  foreach(name cublas cublasLt)
    file(GLOB runtime_dlls "${CUDAToolkit_ROOT}/bin/${name}64_*.dll" "${CUDAToolkit_ROOT}/bin/x64/${name}64_*.dll")
    list(LENGTH runtime_dlls runtime_count)
    if(NOT runtime_count EQUAL 1)
      message(FATAL_ERROR "Expected one ${name} redistributable in ${CUDAToolkit_ROOT}: ${runtime_dlls}")
    endif()
    install(FILES ${runtime_dlls} DESTINATION "${SDCPP_BACKEND}" COMPONENT LocalDreamSdCpp)
  endforeach()
endif()
if(SDCPP_BACKEND MATCHES "^cuda")
  if(EXISTS "${CUDAToolkit_ROOT}/EULA.txt")
    install(FILES "${CUDAToolkit_ROOT}/EULA.txt" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME cuda.txt COMPONENT LocalDreamSdCpp)
  elseif(EXISTS "${CUDAToolkit_ROOT}/LICENSE")
    # A toolkit put together from NVIDIA's redistributable archives (CI).
    install(FILES "${CUDAToolkit_ROOT}/LICENSE" DESTINATION "${SDCPP_BACKEND}/licenses" RENAME cuda.txt COMPONENT LocalDreamSdCpp)
  elseif(EXISTS "${CUDAToolkit_ROOT}/licenses")
    install(DIRECTORY "${CUDAToolkit_ROOT}/licenses/" DESTINATION "${SDCPP_BACKEND}/licenses/cuda" COMPONENT LocalDreamSdCpp)
  else()
    message(FATAL_ERROR "CUDA license files are missing from ${CUDAToolkit_ROOT}")
  endif()
endif()
# A check that the built library is a runtime: it is loaded as the app loads it, and asked for
# its devices through the runtime's own ABI.
option(SDCPP_BUILD_PROBE "Build the runtime probe" OFF)
if(SDCPP_BUILD_PROBE)
  add_executable(sd-runtime-probe probe.cpp)
  target_include_directories(sd-runtime-probe PRIVATE "${SDCPP_RUNTIME_ROOT}")
  target_compile_options(sd-runtime-probe PRIVATE /utf-8 /EHsc)
endif()
