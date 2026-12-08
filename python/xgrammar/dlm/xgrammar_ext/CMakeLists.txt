find_package(tvm_ffi CONFIG REQUIRED)
add_library(
  xgrammar_dlm_parameters MODULE depth_limit.cc fsm_bridge.cc native_schema.cc parameter_grammar.cc
)
target_compile_features(xgrammar_dlm_parameters PRIVATE cxx_std_17)
target_include_directories(xgrammar_dlm_parameters PRIVATE "${XGRAMMAR_SOURCE_DIR}/cpp")
get_target_property(ffi_headers tvm_ffi::header INTERFACE_INCLUDE_DIRECTORIES)
target_include_directories(xgrammar_dlm_parameters BEFORE PRIVATE ${ffi_headers})
target_link_libraries(xgrammar_dlm_parameters PRIVATE xgrammar tvm_ffi::header tvm_ffi::shared)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The linked converter registers thread-local destructors on some error paths. They can run after
  # Python releases TVM's last handle to this module.
  target_link_options(xgrammar_dlm_parameters PRIVATE "LINKER:-z,nodelete")
endif()
set_target_properties(
  xgrammar_dlm_parameters
  PROPERTIES CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN YES
             PREFIX ""
             OUTPUT_NAME "_parameters"
             SUFFIX ".so"
)
install(
  TARGETS xgrammar_dlm_parameters
  LIBRARY DESTINATION dlm/xgrammar_ext
  RUNTIME DESTINATION dlm/xgrammar_ext
)
