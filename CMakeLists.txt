cmake_minimum_required(VERSION 3.20)

project(
  xia_sim_runtime
  VERSION 0.2.0
  DESCRIPTION "Reference software simulation runtime for the XIA target"
  LANGUAGES CXX)

include(GNUInstallDirs)

option(XIA_SIM_BUILD_TESTS "Build the XIA SIM runtime tests" ON)
option(XIA_SIM_ENABLE_WARNINGS "Enable strict compiler warnings" ON)

find_package(Threads REQUIRED)

add_library(xia_sim_runtime STATIC
  src/cuda_abi.cpp
  src/runtime.cpp
)
add_library(xia::sim_runtime ALIAS xia_sim_runtime)

target_compile_features(xia_sim_runtime PUBLIC cxx_std_17)
target_include_directories(xia_sim_runtime
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(xia_sim_runtime PUBLIC Threads::Threads)

if(XIA_SIM_ENABLE_WARNINGS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(xia_sim_runtime PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Wconversion
      -Wshadow
    )
  elseif(MSVC)
    target_compile_options(xia_sim_runtime PRIVATE /W4)
  endif()
endif()

set_target_properties(xia_sim_runtime PROPERTIES
  EXPORT_NAME sim_runtime
  OUTPUT_NAME xia_sim_runtime
  POSITION_INDEPENDENT_CODE ON
)

install(TARGETS xia_sim_runtime
  EXPORT xia_sim_runtime_targets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(PROGRAMS tools/xiasimcc.py
  DESTINATION ${CMAKE_INSTALL_BINDIR}
  RENAME xiasimcc
)
install(EXPORT xia_sim_runtime_targets
  FILE xia_sim_runtime_targets.cmake
  NAMESPACE xia::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/xia_sim_runtime
)

if(XIA_SIM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
