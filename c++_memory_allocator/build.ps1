# Build script (Windows / MSYS2 g++). Produces build\tests.exe, build\bench.exe,
# build\order_book.exe. Run with:  powershell -ExecutionPolicy Bypass -File build.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
New-Item -ItemType Directory -Force "$root\build" | Out-Null

$common = @("-std=c++20", "-Wall", "-Wextra", "-I$root\include")

Write-Host "Building tests (debug instrumentation ON)..."
g++ @common -O1 -g -DHFT_DEBUG "$root\tests\test_main.cpp" -o "$root\build\tests.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Building bench (release, instrumentation OFF)..."
g++ @common -O2 -march=native "$root\bench\bench.cpp" -o "$root\build\bench.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Building order_book demo (release)..."
g++ @common -O2 -march=native "$root\demo\order_book.cpp" -o "$root\build\order_book.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Done. Binaries in build\"
