find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(xia_sim_runtime_tests runtime_tests.cpp)
target_link_libraries(xia_sim_runtime_tests PRIVATE xia::sim_runtime)
target_compile_features(xia_sim_runtime_tests PRIVATE cxx_std_17)

add_test(NAME xia_sim_runtime_unit COMMAND xia_sim_runtime_tests)

set(XIA_SIM_E2E_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/e2e")
set(XIA_SIM_VECTOR_ADD "${XIA_SIM_E2E_DIRECTORY}/vector_add")

add_custom_command(
  OUTPUT "${XIA_SIM_VECTOR_ADD}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${XIA_SIM_E2E_DIRECTORY}"
  COMMAND
    "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/xiasimcc.py"
    --compiler "${CMAKE_CXX_COMPILER}"
    --runtime-root "${PROJECT_SOURCE_DIR}"
    --runtime-library "$<TARGET_FILE:xia_sim_runtime>"
    --verbose
    "${CMAKE_CURRENT_SOURCE_DIR}/vector_add.cu"
    -o "${XIA_SIM_VECTOR_ADD}"
  DEPENDS
    xia_sim_runtime
    "${CMAKE_CURRENT_SOURCE_DIR}/vector_add.cu"
    "${PROJECT_SOURCE_DIR}/tools/xiasimcc.py"
    "${PROJECT_SOURCE_DIR}/include/cuda_runtime.h"
    "${PROJECT_SOURCE_DIR}/include/xia_sim/launch.hpp"
  VERBATIM
)

add_custom_target(xia_sim_vector_add ALL DEPENDS "${XIA_SIM_VECTOR_ADD}")

add_test(NAME xia_sim_vector_add_e2e COMMAND "${XIA_SIM_VECTOR_ADD}")
set_tests_properties(xia_sim_vector_add_e2e PROPERTIES
  ENVIRONMENT "XIA_SIM_TRACE=1"
)

add_test(NAME xia_sim_no_silent_xia_fallback COMMAND "${XIA_SIM_VECTOR_ADD}")
set_tests_properties(xia_sim_no_silent_xia_fallback PROPERTIES
  ENVIRONMENT "XIA_SIM_EXECUTOR=xia;XIA_SIM_TRACE=1"
  WILL_FAIL TRUE
)

set(XIA_SIM_DEVICE_PRINTF "${XIA_SIM_E2E_DIRECTORY}/device_printf")

add_custom_command(
  OUTPUT "${XIA_SIM_DEVICE_PRINTF}"
  COMMAND
    "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/xiasimcc.py"
    --compiler "${CMAKE_CXX_COMPILER}"
    --runtime-root "${PROJECT_SOURCE_DIR}"
    --runtime-library "$<TARGET_FILE:xia_sim_runtime>"
    --verbose
    "${CMAKE_CURRENT_SOURCE_DIR}/device_printf.cu"
    -o "${XIA_SIM_DEVICE_PRINTF}"
  DEPENDS
    xia_sim_runtime
    "${CMAKE_CURRENT_SOURCE_DIR}/device_printf.cu"
    "${PROJECT_SOURCE_DIR}/tools/xiasimcc.py"
    "${PROJECT_SOURCE_DIR}/include/cuda_runtime.h"
    "${PROJECT_SOURCE_DIR}/include/xia_sim/runtime.h"
  VERBATIM
)

add_custom_target(xia_sim_device_printf ALL
  DEPENDS "${XIA_SIM_DEVICE_PRINTF}")

add_test(NAME xia_sim_device_printf_e2e COMMAND "${XIA_SIM_DEVICE_PRINTF}")
set_tests_properties(xia_sim_device_printf_e2e PROPERTIES
  ENVIRONMENT "XIA_SIM_TRACE=1"
  PASS_REGULAR_EXPRESSION "PRINTF TEST PASSED"
)

