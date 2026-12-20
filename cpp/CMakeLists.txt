# Author: @nnn112358
# cmake -S cpp -B build && cmake --build build -j   -> build/chibi
# ローカルの ncnn を使う場合: -DFETCHCONTENT_SOURCE_DIR_NCNN=/path/to/ncnn
cmake_minimum_required(VERSION 3.18)
project(chibi_ncnn CXX C)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(CHIBI_TEST_LIBRARY "Build shared C API library (libchibi_test) for tools/verify.py" OFF)
option(CHIBI_PYTHON "Build the ncnn Python module (build/ncnn/python/ncnn/) for python/chibi_ncnn.py" OFF)

# GGUF Q8_0 を直接読み込む quantize_term=900 に対応した ncnn コミットに固定
set(NCNN_COMMIT ca64aee9ac658bb0a30a4b8fa2631aef1e5b354b)
include(FetchContent)
FetchContent_Declare(
  ncnn
  URL https://github.com/Tencent/ncnn/archive/${NCNN_COMMIT}.tar.gz
  SOURCE_SUBDIR no-auto-add
)
FetchContent_MakeAvailable(ncnn)

foreach(flag VULKAN BUILD_TOOLS BUILD_EXAMPLES BUILD_TESTS BUILD_BENCHMARK PIXEL SIMPLEOCV BF16 INSTALL_SDK)
  set(NCNN_${flag} OFF CACHE BOOL "" FORCE)
endforeach()
set(NCNN_VERSION_STRING ${NCNN_COMMIT})
if(CHIBI_PYTHON)
  # 取得するソースに pybind11 のサブモジュールは含まれないので、pip の pybind11 を使う（-Dpybind11_DIR）。
  # バインディングは画素変換（NCNN_PIXEL）も使う
  set(NCNN_PYTHON ON CACHE BOOL "" FORCE)
  set(NCNN_SYSTEM_PYBIND11 ON CACHE BOOL "" FORCE)
  set(NCNN_PIXEL ON CACHE BOOL "" FORCE)
endif()

# 推論で使用するレイヤーのみ有効化してバイナリサイズとビルド時間を抑える
set(CHIBI_USED_LAYERS
  input split gemm innerproduct embed binaryop layernorm reshape permute rotaryembed sdpa
  convolution1d convolutiondepthwise1d gelu relu packing unpacking cast flatten padding
  concat crop softmax matmul quantize dequantize requantize noop
)
file(GLOB NCNN_LAYERS RELATIVE ${ncnn_SOURCE_DIR}/src/layer ${ncnn_SOURCE_DIR}/src/layer/*.cpp)
foreach(layer ${NCNN_LAYERS})
  string(REPLACE ".cpp" "" layer ${layer})
  if(NOT layer IN_LIST CHIBI_USED_LAYERS)
    set(WITH_LAYER_${layer} OFF CACHE BOOL "" FORCE)
  endif()
endforeach()

add_subdirectory(${ncnn_SOURCE_DIR} ncnn EXCLUDE_FROM_ALL)

find_package(OpenMP)
add_library(chibi_core STATIC
  src/chibi.cpp
  src/text.cpp
  src/vocoder.cpp
)
target_include_directories(chibi_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(chibi_core PUBLIC ncnn)
if(OpenMP_CXX_FOUND)
  target_link_libraries(chibi_core PRIVATE OpenMP::OpenMP_CXX)
endif()

if(NOT MSVC)
  target_compile_options(chibi_core PRIVATE -O3 -Wall -Wextra)
  set_source_files_properties(src/vocoder.cpp PROPERTIES COMPILE_OPTIONS -ffast-math)
endif()

add_executable(chibi src/main.cpp)
target_link_libraries(chibi PRIVATE chibi_core)

if(CHIBI_PYTHON)
  add_custom_target(chibi_python ALL DEPENDS pyncnn)
endif()

if(CHIBI_TEST_LIBRARY)
  add_library(chibi_test SHARED src/capi.cpp)
  target_link_libraries(chibi_test PRIVATE chibi_core)
endif()
