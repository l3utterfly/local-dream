# Layla's stable-diffusion.cpp runtime

The engine Layla runs stable-diffusion.cpp through, on every platform: one library per backend
with sd.cpp and ggml inside and a small C ABI outside.

| File | What it is |
|---|---|
| `SdCppEngine.h`, `SdCppEngine.cpp` | The engine: explicit model, upscaler and detailer handles, JSON options in, JSON results and events out |
| `SdCppRuntimeApi.h` | The C ABI of a runtime library: `localdream_sd_get_api` and the table it returns |
| `SdCppRuntimeExports.cpp` | That ABI over the engine |
| `SdCppMetalBudget.h` | The memory budget of the iOS Metal runtime |
| `runtime.json.in` | The build facts written beside each runtime |
| `linux/` | The Linux runtimes: `liblocaldream-sd-<backend>.so` |
| `windows/` | The Windows runtimes: `localdream-sd-<backend>.dll`, and `build.ps1`, which builds and checks one |

Who builds what:

- **Linux and Windows** (`cpu`, `vulkan`, `cuda12`, `cuda13`): here, by
  `.github/workflows/layla-sd-linux-runtime.yml` and `layla-sd-windows-runtime.yml`, one artifact
  a backend (`layla-sd-<platform>-x64-<backend>`). Each job checks that the library exports its
  entry point alone, and loads the CPU runtime. Layla downloads the artifacts of the commit it
  pins into the Local Dream mini-app's packs (`modules/local-dream/scripts/sd_runtime_ci.py`
  there), and signs the Windows libraries itself.
- **Android** (inside `libdit_engine.so`) and **iOS** (`localdream_sd.framework`): by Layla's
  own recipes, from these sources.

The CUDA runtimes link cuBLAS and cudart as shared libraries and are published without them:
Layla supplies those once for all of its GPU modules.

A change to the ABI raises `SDCPP_RUNTIME_ABI`; every platform's loader checks it.
