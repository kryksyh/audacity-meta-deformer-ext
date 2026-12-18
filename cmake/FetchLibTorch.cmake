# Run explicitly from a clean directory with cmake -DSDK=<target> -P ...
cmake_minimum_required(VERSION 3.24)

if(SDK STREQUAL "linux-x86_64-cpu")
    set(path "cpu/libtorch-shared-with-deps-2.10.0%2Bcpu.zip")
    set(sha256 c5bf8efda9224a2d971b19d1ef6cf3ba6fee8ab53e69c49427db003d1d300496)
elseif(SDK STREQUAL "macos-arm64-mps")
    set(path "cpu/libtorch-macos-arm64-2.15.0.zip")
    set(sha256 9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70)
elseif(SDK STREQUAL "windows-x86_64-cpu")
    set(path "cpu/libtorch-win-shared-with-deps-2.10.0%2Bcpu.zip")
    set(sha256 6125e881930a983f77b0c72e291af2908d54d454cf662f81641076f41713b562)
elseif(SDK STREQUAL "windows-x86_64-cu128")
    set(path "cu128/libtorch-win-shared-with-deps-2.10.0%2Bcu128.zip")
    set(sha256 16803eea936230646e6c48464887893c0c6f6db4fbc2f7ec9329da6549ad63e8)
else()
    message(FATAL_ERROR "Specify a supported -DSDK=<target> from README.md")
endif()

if(EXISTS "libtorch")
    message(FATAL_ERROR "Use a clean directory to avoid mixing SDKs in libtorch/")
endif()
set(archive "${CMAKE_CURRENT_BINARY_DIR}/libtorch-${SDK}.zip")
message(STATUS "Downloading and verifying ${path}")
file(DOWNLOAD "https://download.pytorch.org/libtorch/${path}" "${archive}"
     TLS_VERIFY ON EXPECTED_HASH "SHA256=${sha256}" INACTIVITY_TIMEOUT 120)
file(ARCHIVE_EXTRACT INPUT "${archive}")
file(REMOVE "${archive}")

if(SDK STREQUAL "macos-arm64-mps")
    # The Metal wheel contains the native MLX SDK and the compiled shaders.
    set(archive "${CMAKE_CURRENT_BINARY_DIR}/mlx-metal.whl")
    message(STATUS "Downloading and verifying MLX 0.32.5")
    file(DOWNLOAD
        "https://files.pythonhosted.org/packages/82/9f/de0f97f5f59cef6335c5a22ce9f262da0f1743f70e7ab080286f5fb3bdee/mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl"
        "${archive}" TLS_VERIFY ON INACTIVITY_TIMEOUT 120
        EXPECTED_HASH SHA256=c662c3543b9c5da2cbe121269cdf099d14447a48dac2d4d3e96965df3629c787)
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION libtorch)
    file(COPY libtorch/mlx_metal-0.32.5.dist-info/licenses/LICENSE DESTINATION libtorch/mlx)
    file(REMOVE "${archive}")
endif()
