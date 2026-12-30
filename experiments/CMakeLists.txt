# Builds the programs of the experiments:
#
#   cmake -S experiments -B build -DCULKAN_DIR=../culkan && cmake --build build -j
cmake_minimum_required(VERSION 3.21)
project(culkan_experiments LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Only the header is needed here. The library itself is chosen when an experiment starts.
set(CULKAN_DIR "${CMAKE_SOURCE_DIR}/../../culkan" CACHE PATH "The source of Culkan")
if(NOT EXISTS "${CULKAN_DIR}/include/culkan/culkan.h")
    message(FATAL_ERROR "There is no Culkan in ${CULKAN_DIR}. Set CULKAN_DIR to its source")
endif()

find_package(Vulkan REQUIRED COMPONENTS glslangValidator)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# How many squares and triangles the two scenes consist of. The shaders and the programs have to agree on that.
set(RASTER_GRID_N 64)
set(VERTEX_GRID_N 2400)

set(shaders)
function(add_shader file)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "PREFIX" "OPTIONS")
    set(result ${CMAKE_BINARY_DIR}/${arg_PREFIX}${file}.spv)
    add_custom_command(OUTPUT ${result} DEPENDS programs/shaders/${file}
        COMMAND Vulkan::glslangValidator -V --quiet ${arg_OPTIONS}
            --define-macro GRID_N=${RASTER_GRID_N}u --define-macro VTX_GRID_N=${VERTEX_GRID_N}u
            -o ${result} ${CMAKE_SOURCE_DIR}/programs/shaders/${file})
    set(shaders ${shaders} ${result} PARENT_SCOPE)
endfunction()
foreach(name raster.vert raster.frag vertex_heavy.vert vertex_heavy.frag scene.vert scene.frag)
    add_shader(${name})
endforeach()
foreach(name raster.frag vertex_heavy.vert)
    add_shader(${name} PREFIX counting_ OPTIONS --define-macro COUNT_SMS=1)
endforeach()
add_custom_target(shaders DEPENDS ${shaders})

add_library(gpu_work STATIC programs/gpu_work.cpp)
target_include_directories(gpu_work PUBLIC programs ${CULKAN_DIR}/include)
target_compile_definitions(gpu_work PRIVATE RASTER_GRID_N=${RASTER_GRID_N}u VERTEX_GRID_N=${VERTEX_GRID_N}u)
# Vulkan's structures have many fields that stay 0, so do not ask for all of them.
target_compile_options(gpu_work PUBLIC -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(gpu_work PUBLIC Vulkan::Vulkan CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS})

foreach(program culkan_micro culkan_vr culkan_where)
    add_executable(${program} programs/${program}.cpp)
    target_link_libraries(${program} PRIVATE gpu_work)
    add_dependencies(${program} shaders)
endforeach()

# The driving benchmark runs a neural network with TensorRT. It is for a Jetson, where TensorRT comes with JetPack.
find_path(TENSORRT_INCLUDE_DIR NvInfer.h)
find_library(TENSORRT_LIBRARY nvinfer)
if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY)
    add_executable(culkan_driving programs/driving/culkan_driving.cpp)
    target_include_directories(culkan_driving SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(culkan_driving PRIVATE gpu_work ${TENSORRT_LIBRARY} CUDA::cudart)
    add_dependencies(culkan_driving shaders)
endif()

# The gaming benchmark runs a language model with llama.cpp, which has to be built before, with CUDA. The paper used
# its version b3e1666.
set(LLAMA_DIR "" CACHE PATH "The source of llama.cpp. Without it, the gaming benchmark is left out")
set(LLAMA_BUILD_DIR "${LLAMA_DIR}/build" CACHE PATH "The folder in which llama.cpp was built")
if(LLAMA_DIR)
    foreach(library llama ggml ggml-base)
        find_library(${library}_library ${library} PATHS ${LLAMA_BUILD_DIR}/bin NO_DEFAULT_PATH REQUIRED)
        list(APPEND llama_libraries ${${library}_library})
    endforeach()
    add_executable(culkan_gaming
        programs/gaming/culkan_gaming.cpp
        programs/gaming/characters.cpp
        programs/gaming/renderer.cpp
    )
    target_include_directories(culkan_gaming PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
    target_link_libraries(culkan_gaming PRIVATE gpu_work ${llama_libraries})
    set_target_properties(culkan_gaming PROPERTIES BUILD_RPATH ${LLAMA_BUILD_DIR}/bin)
    add_dependencies(culkan_gaming shaders)
endif()
