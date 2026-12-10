cmake_minimum_required(VERSION 3.16)
project(licht_fused_scatter_npu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(RUN_MODE "npu" CACHE STRING "Ascend run mode")
set(SOC_VERSION "${SOC_VERSION}" CACHE STRING "Ascend SoC version")
if (NOT SOC_VERSION)
  set(SOC_VERSION "Ascend910B3")
endif()

if (NOT ASCEND_HOME_PATH)
  if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
  elseif (DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
  else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}" CACHE PATH
    "Ascend CANN package path")

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import torch,sys; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if (TORCH_CMAKE_PREFIX)
  list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
endif()

execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
  OUTPUT_VARIABLE PY_EXT_SUFFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import torch_npu, pathlib; print(pathlib.Path(torch_npu.__file__).resolve().parent)"
  OUTPUT_VARIABLE TORCH_NPU_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')"
  OUTPUT_VARIABLE TORCH_LIB_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

find_package(Torch REQUIRED)

if(EXISTS ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
  set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
  set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
  set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
else()
  message(FATAL_ERROR "ascendc_kernel_cmake does not exist; check CANN install")
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(licht_npu_kernels SHARED fused_scatter_npu_kernel.cpp)

add_library(licht_fused_scatter_npu MODULE fused_scatter_npu.cpp)
set_target_properties(licht_fused_scatter_npu PROPERTIES
  PREFIX ""
  SUFFIX "${PY_EXT_SUFFIX}"
)

target_compile_definitions(licht_fused_scatter_npu PRIVATE
  TORCH_API_INCLUDE_EXTENSION_H
  TORCH_EXTENSION_NAME=licht_fused_scatter_npu)

# torch-npu vendors an older ACL header set. Prefer the selected CANN toolkit
# so aclrtHostRegister/aclrtHostUnregister declarations match libascendcl.
target_include_directories(licht_fused_scatter_npu BEFORE PRIVATE
  ${ASCEND_HOME_PATH}/include
  ${ASCEND_HOME_PATH}/include/aclnn
)
target_include_directories(licht_fused_scatter_npu PRIVATE
  ${Python3_INCLUDE_DIRS}
  ${TORCH_INCLUDE_DIRS}
  ${TORCH_NPU_PATH}/include
  ${TORCH_NPU_PATH}/include/third_party/acl/inc
  ${TORCH_NPU_PATH}/include/third_party/hccl/inc
  ${ASCEND_HOME_PATH}/include
  ${ASCEND_HOME_PATH}/include/aclnn
  ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_directories(licht_fused_scatter_npu PRIVATE
  ${TORCH_LIB_PATH}
  ${TORCH_NPU_PATH}/lib
  ${ASCEND_HOME_PATH}/lib64
)

target_link_libraries(licht_fused_scatter_npu PRIVATE
  ${TORCH_LIBRARIES}
  torch_python
  torch_npu
  ascendcl
  licht_npu_kernels
)

target_link_options(licht_fused_scatter_npu PRIVATE
  "-Wl,-rpath,$ORIGIN:$ORIGIN/lib:${TORCH_LIB_PATH}:${TORCH_NPU_PATH}/lib:${ASCEND_HOME_PATH}/lib64")
