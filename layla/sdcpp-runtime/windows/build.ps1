# Builds one Windows runtime, localdream-sd-<backend>.dll, into <BuildRoot>\package\<backend>:
# what .github/workflows/layla-sd-windows-runtime.yml runs for each backend, and it runs the same
# on a developer's machine.
#
#   layla\sdcpp-runtime\windows\build.ps1 -Backend cpu|vulkan|cuda12|cuda13 [-BuildRoot <dir>]
#       [-CudaRoot <toolkit>] [-VulkanRoot <sdk>] [-Ccache] [-NvccThreads <n>] [-Jobs <n>]
#
# The package folder gets the library, runtime.json (what it was built from) and licenses\. A CUDA
# runtime is packaged without cuBLAS and cudart: Layla supplies those once for all of its GPU
# modules. The script then checks that the library exports its entry point alone, and loads the
# CPU runtime and asks it for its devices (a GPU runtime needs a driver the build machine may
# not have).
#
# Needs Visual Studio 2022 with the C++ tools, CMake and Ninja; for cuda* the toolkit of that line
# (-CudaRoot, or CUDA_PATH), for vulkan the Vulkan SDK (-VulkanRoot, or VULKAN_SDK).
param(
  [Parameter(Mandatory)][ValidateSet('cpu', 'vulkan', 'cuda12', 'cuda13')][string]$Backend,
  [string]$BuildRoot,
  [string]$CudaRoot = $env:CUDA_PATH,
  [string]$VulkanRoot = $env:VULKAN_SDK,
  # Compile C and C++ through ccache (must be on PATH).
  [switch]$Ccache,
  [int]$NvccThreads = 4,
  [int]$Jobs = [Environment]::ProcessorCount
)
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
if (!$BuildRoot) { $BuildRoot = Join-Path $PSScriptRoot '..\..\..\build-sdcpp-runtime' }
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
$build = Join-Path $BuildRoot $Backend
$package = Join-Path $BuildRoot 'package'
function Run([string]$program, [string[]]$arguments) {
  & $program @arguments
  if ($LASTEXITCODE -ne 0) { throw "$program failed with exit code $LASTEXITCODE" }
}

# The MSVC x64 environment, for this process alone.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio 2022 with the C++ x64 tools was not found.' }
$environment = & cmd.exe /d /c ('call "' + (Join-Path $vs 'VC/Auxiliary/Build/vcvarsall.bat') + '" x64 >nul && set')
if ($LASTEXITCODE -ne 0) { throw 'Cannot activate MSVC.' }
foreach ($line in $environment) {
  if ($line -match '^([^=]+)=(.*)$' -and $Matches[1] -notmatch '^CUDA_') {
    [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
  }
}
$compiler = (Get-Command cl.exe).Source.Replace('\', '/')
$cmake = (Get-Command cmake.exe).Source
if (!(Get-Command ninja.exe -ErrorAction SilentlyContinue)) { throw 'Ninja is not on PATH.' }

$arguments = @('-S', $source, '-B', $build, '-G', 'Ninja', '-Wno-dev', '-DCMAKE_BUILD_TYPE=Release', "-DSDCPP_BACKEND=$Backend",
  "-DCMAKE_C_COMPILER=$compiler", "-DCMAKE_CXX_COMPILER=$compiler", '-DSDCPP_BUILD_PROBE=ON', '-DSDCPP_INSTALL_CUDA_LIBRARIES=OFF')
if ($Ccache) {
  if (!(Get-Command ccache -ErrorAction SilentlyContinue)) { throw 'ccache is not on PATH.' }
  $arguments += @('-DCMAKE_C_COMPILER_LAUNCHER=ccache', '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache')
}
if ($Backend -like 'cuda*') {
  if (!$CudaRoot -or !(Test-Path -LiteralPath (Join-Path $CudaRoot 'bin/nvcc.exe'))) { throw "$Backend needs the CUDA toolkit: -CudaRoot" }
  # Untyped CMake cache strings can retain backslashes in generated install scripts.
  $CudaRoot = [IO.Path]::GetFullPath($CudaRoot).Replace('\', '/')
  $arguments += @("-DCUDAToolkit_ROOT=$CudaRoot", "-DCMAKE_CUDA_COMPILER=$CudaRoot/bin/nvcc.exe", "-DCMAKE_CUDA_HOST_COMPILER=$compiler",
    "-DSDCPP_NVCC_THREADS=$NvccThreads")
} elseif ($Backend -eq 'vulkan') {
  if (!$VulkanRoot -or !(Test-Path -LiteralPath (Join-Path $VulkanRoot 'Bin/glslc.exe'))) { throw 'vulkan needs the Vulkan SDK: -VulkanRoot' }
  $VulkanRoot = [IO.Path]::GetFullPath($VulkanRoot).Replace('\', '/')
  $arguments += @("-DVulkan_INCLUDE_DIR=$VulkanRoot/Include", "-DVulkan_LIBRARY=$VulkanRoot/Lib/vulkan-1.lib",
    "-DVulkan_GLSLC_EXECUTABLE=$VulkanRoot/Bin/glslc.exe", "-DCMAKE_PREFIX_PATH=$VulkanRoot")
}
Run $cmake $arguments
Run $cmake @('--build', $build, '--parallel', "$Jobs", '--target', 'local_dream_sd_runtime', 'sd-runtime-probe')
Run $cmake @('--install', $build, '--prefix', $package, '--component', 'LocalDreamSdCpp')
if ($Ccache) { & ccache --show-stats }

$library = Join-Path $package "$Backend\localdream-sd-$Backend.dll"
# A runtime's sd.cpp and ggml are its own: nothing but the entry point may be exported.
$exports = @((& dumpbin.exe /nologo /exports $library) | ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)') { $Matches[1] } })
Write-Host "exports: $($exports -join ', ')"
if (($exports -join ',') -ne 'localdream_sd_get_api') { throw "$library exports more than its entry point." }
Get-Content -LiteralPath (Join-Path $package "$Backend\runtime.json") | Write-Host
if ($Backend -eq 'cpu') { Run (Join-Path $build 'sd-runtime-probe.exe') @($library, 'cpu') }
Write-Host "Runtime: $library"
