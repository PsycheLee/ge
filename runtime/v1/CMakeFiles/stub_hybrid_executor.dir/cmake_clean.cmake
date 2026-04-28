file(REMOVE_RECURSE
  "CMakeFiles/stub_hybrid_executor"
  "stub_executor_utils.cc"
  "stub_hybrid_davinci_model.cc"
  "stub_npu_memory_allocator.cc"
  "stub_single_op.cc"
  "stub_single_op_manager.cc"
  "stub_stream_resource.cc"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/stub_hybrid_executor.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
