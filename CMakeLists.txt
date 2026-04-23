cmake_minimum_required(VERSION 3.18)

# Enable CXX first so CMAKE_CXX_COMPILER is known, then use it as
# the CUDA host compiler. This must happen before project() enables CUDA.
project(_pre LANGUAGES CXX)

# Bind nvcc to the same cl.exe that CMake found for C++.
# This prevents the "cannot get compiler info" error when CLion runs
# nvcc outside of a VS Developer Command Prompt environment.
set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}"
    CACHE FILEPATH "CUDA host compiler" FORCE)

project(CoalMineRenderer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 4090 = sm_89, A100 = sm_80
set(CMAKE_CUDA_ARCHITECTURES "80;89")

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

if(MSVC)
    # /utf-8 must be wrapped in -Xcompiler for CUDA files,
    # otherwise nvcc rejects the bare MSVC flag and CLion's
    # code analysis step fails with "cannot get compiler info".
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

# Sources
set(CUDA_SOURCES
    src/main.cu
    src/render/renderer.cu
    src/scene/test_scenes.cu
    src/scene/coal_mine.cu
    src/util/obj_loader.cu
)

set(CPP_SOURCES
    src/util/image_io.cpp
    src/util/texture_loader.cpp
)

add_executable(CoalMineRenderer ${CUDA_SOURCES} ${CPP_SOURCES})

target_include_directories(CoalMineRenderer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

set_target_properties(CoalMineRenderer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
