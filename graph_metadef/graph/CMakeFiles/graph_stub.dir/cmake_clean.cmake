file(REMOVE_RECURSE
  "CMakeFiles/graph_stub"
  "stub_args_format_desc.cc"
  "stub_ascend_string.cc"
  "stub_attr_value.cc"
  "stub_axis_constants.cc"
  "stub_custom_op_factory.cc"
  "stub_ge_tensor.cc"
  "stub_gnode.cc"
  "stub_graph.cc"
  "stub_graph_utils_ex.cc"
  "stub_hcom_topo_info.cc"
  "stub_inference_context.cc"
  "stub_ir_definitions_recover.cc"
  "stub_node_utils_ex.cc"
  "stub_op_desc_utils.cc"
  "stub_op_desc_utils_ex.cc"
  "stub_operator.cc"
  "stub_operator_factory.cc"
  "stub_opsproto_manager.cc"
  "stub_runtime_inference_context.cc"
  "stub_screen_printer.cc"
  "stub_shape_refiner.cc"
  "stub_tensor.cc"
  "stub_tensor_adapter.cc"
  "stub_types.cc"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/graph_stub.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
