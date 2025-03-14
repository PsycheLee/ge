add_library(autofuse_ut OBJECT
        ./loop_api_unittest.cpp
        ./loop_ascir_lowerer_pruner_unittest.cpp
        ./loop_lowering_manager_asc_backend_unittest.cpp
        ./loop_lowering_manager_lowering_strategy_unittest.cpp
        ./loop_lowering_manager_node_lowering_unittest.cpp
        ./ascir_ops.h
        ./asc_backend_fusion_decider_unittest.cpp
        ./asc_backend_post_processor_unittest.cpp
        ./asc_graph_axis_mapping_unittest.cpp
        ./autofuse_backend_stub.cpp
        ./autofuse_utils_unittest.cpp
        ./fusion_strategy_solver_manual_test.cpp
        ./fusion_strategy_solver_unittest.cpp
        ../../eager_style_graph_builder/all_ops.cpp
        ../../eager_style_graph_builder/all_ops.h
        ../../eager_style_graph_builder/all_ops_cpp.h
        ../../eager_style_graph_builder/compliant_op_desc_builder.cpp
        ../../eager_style_graph_builder/compliant_op_desc_builder.h
        ../../eager_style_graph_builder/esb_funcs.cpp
        ../../eager_style_graph_builder/esb_funcs.h
        ../../eager_style_graph_builder/esb_funcs_cpp.h
        ../../eager_style_graph_builder/esb_graph.cpp
        ../../eager_style_graph_builder/esb_graph.h
        ../../eager_style_graph_builder/esb_tensor.h
)

target_include_directories(autofuse_ut PRIVATE
        ${CODE_ROOT_DIR}/tests/ut/framework/easy_graph/include
        ${CODE_ROOT_DIR}/tests/ut/framework/ge_graph_dsl/include
)

target_link_libraries(autofuse_ut
        asc_slog_stub
        easy_graph
        ge_graph_dsl
        aihacb_autofusion
        ascend_ir
        graph_base
        graph
        metadef_headers
        GTest::gtest
        json
)