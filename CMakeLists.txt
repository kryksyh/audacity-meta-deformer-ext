# Build this bundle independently of the editor.
cmake_minimum_required(VERSION 3.24)
project(DeFormerExtension LANGUAGES CXX)

option(DEFORMER_TESTS "Compare native inference with the upstream Python model" OFF)
set(TORCH_LICENSE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/torch-notices" CACHE PATH "LibTorch license and notices")

set(package_suffix mext)
if(MSVC)
    # This is a C++ consumer of prebuilt DLLs. TorchConfig for the CUDA SDK
    # would additionally require nvcc and the development toolkit on the host.
    find_path(TORCH_INSTALL_PREFIX NAMES include/ATen/ATen.h REQUIRED)
    set(torch_lib "${TORCH_INSTALL_PREFIX}/lib")
    set(TORCH_LIBRARIES "${torch_lib}/torch.lib" "${torch_lib}/torch_cpu.lib" "${torch_lib}/c10.lib")
    if(EXISTS "${torch_lib}/torch_cuda.lib")
        # Audacity's ZIP reader uses signed 32-bit offsets. CUDA exceeds
        # that limit, so offer a ZIP for extraction with a system archiver.
        set(use_cuda ON)
        set(package_suffix zip)
        list(APPEND TORCH_LIBRARIES "${torch_lib}/torch_cuda.lib" "${torch_lib}/c10_cuda.lib")
    endif()
else()
    find_package(Torch 2.6 REQUIRED)
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" arch)
if(APPLE)
    set(platform macos)
    include(cmake/RelocateMacLibrary.cmake)
    if(CMAKE_OSX_ARCHITECTURES)
        set(arch "${CMAKE_OSX_ARCHITECTURES}")
    endif()
    set(rpath "@loader_path")
    file(GLOB runtime "${TORCH_INSTALL_PREFIX}/lib/libtorch*.dylib"
                      "${TORCH_INSTALL_PREFIX}/lib/libc10*.dylib"
                      "${TORCH_INSTALL_PREFIX}/lib/libomp.dylib")
elseif(WIN32)
    set(platform windows)
    if(arch STREQUAL "amd64")
        set(arch x86_64)
    endif()
    file(GLOB runtime "${TORCH_INSTALL_PREFIX}/lib/*.dll")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(platform linux)
    set(rpath "$ORIGIN")
    file(GLOB runtime "${TORCH_INSTALL_PREFIX}/lib/libtorch*.so"
                      "${TORCH_INSTALL_PREFIX}/lib/libc10*.so"
                      "${TORCH_INSTALL_PREFIX}/lib/libgomp*.so*")
else()
    message(FATAL_ERROR "Unsupported Audacity extension platform")
endif()
if(arch STREQUAL "aarch64")
    set(arch arm64)
endif()
if(NOT arch MATCHES "^(arm64|x86_64)$")
    message(FATAL_ERROR "Build for a single x86_64 or arm64 target")
endif()

set(bundle "${CMAKE_CURRENT_BINARY_DIR}/bundle")
set(native_dir "platform/${platform}/${arch}")
add_library(deformer SHARED bridge.cpp model.cpp)
target_compile_features(deformer PRIVATE cxx_std_17)
target_include_directories(deformer PUBLIC include)
target_link_libraries(deformer PRIVATE "${TORCH_LIBRARIES}")
if(APPLE AND arch STREQUAL "arm64")
    set(MLX_ROOT "${TORCH_INSTALL_PREFIX}/mlx" CACHE PATH "MLX Metal SDK")
    target_sources(deformer PRIVATE mlxnetwork.cpp)
    target_compile_features(deformer PRIVATE cxx_std_20)
    target_compile_definitions(deformer PRIVATE DEFORMER_MLX)
    target_include_directories(deformer SYSTEM PRIVATE "${MLX_ROOT}/include")
    target_link_libraries(deformer PRIVATE "${MLX_ROOT}/lib/libmlx.dylib")
    list(APPEND runtime "${MLX_ROOT}/lib/libmlx.dylib" "${MLX_ROOT}/lib/mlx.metallib")
endif()
if(MSVC)
    target_compile_options(deformer PRIVATE /bigobj /permissive- /utf-8)
    target_compile_definitions(deformer PRIVATE NOMINMAX)
    target_include_directories(deformer SYSTEM PRIVATE "${TORCH_INSTALL_PREFIX}/include"
        "${TORCH_INSTALL_PREFIX}/include/torch/csrc/api/include")
    if(use_cuda)
        # Match PyTorch's Caffe2Targets.cmake so the CUDA dispatcher is
        # registered even though our code uses device-independent ATen calls.
        target_link_options(deformer PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
    endif()
endif()
set_target_properties(deformer PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "${rpath}"
    LIBRARY_OUTPUT_DIRECTORY "${bundle}/${native_dir}/$<0:>"
    RUNTIME_OUTPUT_DIRECTORY "${bundle}/${native_dir}/$<0:>"
)

# Explicit zip entries prevent stale libraries from previous builds getting in.
set(files manifest.json effect.js README.md LICENSES/GPL-3.0-only.txt LICENSES/CC-BY-NC-4.0.txt)
set(inputs ${files})
foreach(file IN LISTS files)
    configure_file("${file}" "${bundle}/${file}" COPYONLY)
endforeach()
if(APPLE AND arch STREQUAL "arm64")
    configure_file("${MLX_ROOT}/LICENSE" "${bundle}/LICENSES/MLX.txt" COPYONLY)
    configure_file("${MLX_ROOT}/include/metal_cpp/LICENSE.txt" "${bundle}/LICENSES/metal-cpp.txt" COPYONLY)
    configure_file("torch-notices/NOTICE-2.15" "${bundle}/torch/NOTICE-2.15" COPYONLY)
    list(APPEND inputs "${MLX_ROOT}/LICENSE" "${MLX_ROOT}/include/metal_cpp/LICENSE.txt" torch-notices/NOTICE-2.15)
    list(APPEND files LICENSES/MLX.txt LICENSES/metal-cpp.txt torch/NOTICE-2.15)
endif()
foreach(file LICENSE NOTICE)
    configure_file("${TORCH_LICENSE_DIR}/${file}" "${bundle}/torch/${file}" COPYONLY)
    list(APPEND inputs "${TORCH_LICENSE_DIR}/${file}")
    list(APPEND files "torch/${file}")
endforeach()
if(NOT runtime)
    message(FATAL_ERROR "Expected a shared LibTorch SDK in ${TORCH_INSTALL_PREFIX}")
endif()
list(FILTER runtime EXCLUDE REGEX "/[^/]*(python|test|backend_with_compiler|aoti_custom_ops)[^/]*$")
file(MAKE_DIRECTORY "${bundle}/${native_dir}")
foreach(lib IN LISTS runtime)
    get_filename_component(name "${lib}" NAME)
    set(dest "${bundle}/${native_dir}/${name}")
    if(use_cuda AND DEFINED ENV{GITHUB_ACTIONS})
        # Avoid a second multi-gigabyte copy of the CUDA libraries on CI.
        file(CREATE_LINK "${lib}" "${dest}" COPY_ON_ERROR)
    else()
        configure_file("${lib}" "${dest}" COPYONLY)
    endif()
    if(APPLE AND name MATCHES "[.]dylib$")
        relocate_mac_library("${dest}")
    endif()
    list(APPEND files "${native_dir}/${name}")
endforeach()

set(package "${CMAKE_CURRENT_BINARY_DIR}/DeFormer.${package_suffix}")
add_custom_command(OUTPUT "${package}"
    COMMAND "${CMAKE_COMMAND}" -E tar cf "${package}"
            --format=zip ${files} "${native_dir}/$<TARGET_FILE_NAME:deformer>"
    WORKING_DIRECTORY "${bundle}"
    DEPENDS deformer ${inputs} ${runtime} "${CMAKE_CURRENT_LIST_FILE}"
    VERBATIM
)
add_custom_target(package_deformer ALL DEPENDS "${package}")

if(DEFORMER_TESTS)
    enable_testing()
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_executable(compare tests/compare.cpp)
    target_compile_features(compare PRIVATE cxx_std_17)
    target_compile_definitions(compare PRIVATE EXTENSION_CONSUMER)
    target_link_libraries(compare PRIVATE deformer)
    add_test(NAME parity COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/parity.py" $<TARGET_FILE:compare>)
    set_tests_properties(parity PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=3;MKL_NUM_THREADS=3")
    if(APPLE AND arch STREQUAL "arm64")
        add_test(NAME automatic COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/parity.py"
                 $<TARGET_FILE:compare> --device auto)
        set_tests_properties(automatic PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=3;MKL_NUM_THREADS=3")
    endif()
    if(WIN32)
        set_tests_properties(parity PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:deformer>")
    endif()
endif()
