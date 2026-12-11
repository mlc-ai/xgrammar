get_target_property(XGRAMMAR_SOURCE_DIR xgrammar SOURCE_DIR)
set(DLM_SRC "${CMAKE_CURRENT_SOURCE_DIR}/_native")
if(SKBUILD_STATE STREQUAL "editable")
  # An editable wheel's RECORD may list only its import hook, even when DLM was requested.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_editable_dlm_build.txt" "XGRAMMAR_BUILD_DLM=ON\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_editable_dlm_build.txt" DESTINATION dlm)
endif()
# This subdirectory is only entered for an enabled DLM build. Install the runtime sources (including
# nvcc inputs) beside the matching shared libraries.
install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/"
  DESTINATION dlm
  FILES_MATCHING
  PATTERN "*.py"
  PATTERN "*.cc"
  PATTERN "*.cpp"
  PATTERN "*.h"
  PATTERN "*.hpp"
  PATTERN "*.cu"
  PATTERN "*.cuh"
  PATTERN "CMakeLists.txt"
  PATTERN "__pycache__" EXCLUDE
  PATTERN ".*" EXCLUDE
)
install(
  DIRECTORY licenses
  DESTINATION dlm
  PATTERN ".*" EXCLUDE
)
add_library(
  xgrammar_dlm_stack SHARED "${DLM_SRC}/stack/stack_native.cpp"
                            "${DLM_SRC}/frontier/choice_frontier_core.cpp"
)
target_compile_features(xgrammar_dlm_stack PRIVATE cxx_std_17)
target_include_directories(xgrammar_dlm_stack PRIVATE "${DLM_SRC}/frontier")
find_package(Threads REQUIRED)
target_link_libraries(xgrammar_dlm_stack PRIVATE Threads::Threads)
set_target_properties(
  xgrammar_dlm_stack
  PROPERTIES PREFIX ""
             OUTPUT_NAME "_stack_native"
             SUFFIX ".so"
             WINDOWS_EXPORT_ALL_SYMBOLS YES
)
install(
  TARGETS xgrammar_dlm_stack
  LIBRARY DESTINATION dlm/_impl/stack_compiler/native_v3
  RUNTIME DESTINATION dlm/_impl/stack_compiler/native_v3
)

add_subdirectory(xgrammar_ext)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(xgrammar_dlm_parameters PRIVATE "LINKER:-z,defs")
endif()
