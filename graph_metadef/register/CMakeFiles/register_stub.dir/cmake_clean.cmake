file(REMOVE_RECURSE
  "CMakeFiles/register_stub"
  "stub_core_num_utils.cc"
  "stub_hidden_input_func_registry.cc"
  "stub_hidden_inputs_func_registry.cc"
  "stub_op_def.cc"
  "stub_op_def_factory.cc"
  "stub_op_impl_registry.cc"
  "stub_op_impl_registry_base.cc"
  "stub_op_impl_registry_holder_manager.cc"
  "stub_op_impl_space_registry.cc"
  "stub_op_lib_register.cc"
  "stub_op_lib_register_impl.cc"
  "stub_op_tiling.cc"
  "stub_op_tiling_info.cc"
  "stub_op_tiling_registry.cc"
  "stub_opp_so_manager.cc"
  "stub_optimization_option_registry.cc"
  "stub_register.cc"
  "stub_register_base.cc"
  "stub_stream_manage_func_registry.cc"
  "stub_tilingdata_base.cc"
  "stub_tuning_bank_key_registry.cc"
  "stub_tuning_tiling_registry.cc"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/register_stub.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
