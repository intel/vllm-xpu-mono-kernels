cmake_minimum_required(VERSION 3.26)
project(vllm_xpu_mono LANGUAGES CXX)

# Builds one library per model folder (models/<name>/CMakeLists.txt):
# libmono_<name>.so with its ops in torch.ops.xpu_mono_<name>.
#
#   MONO_MODELS   ";"- or ","-separated folder names to build (setup.py passes
#                 the ones whose build.json requirements are met)
#   MONO_AOT_DEVICES_<name>   per-model AOT target override ("" = JIT)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(MONO_COMMON_DIR ${CMAKE_SOURCE_DIR}/csrc/common)
if(NOT MONO_OUTPUT_DIR)
  set(MONO_OUTPUT_DIR ${CMAKE_BINARY_DIR}/models)
endif()
include(${CMAKE_SOURCE_DIR}/cmake/mono.cmake)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE _TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH ${_TORCH_PREFIX})
find_package(Torch REQUIRED)
get_filename_component(_TORCH_LIB_DIR "${TORCH_LIBRARY}" DIRECTORY)
find_library(C10_XPU_LIB c10_xpu PATHS ${_TORCH_LIB_DIR} REQUIRED NO_DEFAULT_PATH)
find_library(TORCH_XPU_LIB torch_xpu PATHS ${_TORCH_LIB_DIR} REQUIRED NO_DEFAULT_PATH)

if(NOT DEFINED MONO_MODELS)
  file(GLOB _dirs RELATIVE ${CMAKE_SOURCE_DIR}/models ${CMAKE_SOURCE_DIR}/models/*)
  set(MONO_MODELS "")
  foreach(d ${_dirs})
    if(EXISTS ${CMAKE_SOURCE_DIR}/models/${d}/CMakeLists.txt)
      list(APPEND MONO_MODELS ${d})
    endif()
  endforeach()
endif()
string(REPLACE "," ";" MONO_MODELS "${MONO_MODELS}")
foreach(m ${MONO_MODELS})
  add_subdirectory(models/${m})
endforeach()
message(STATUS "vllm-xpu-mono: building models: ${MONO_MODELS}")
