add_library(autofuse_ut OBJECT
        ./loop_api_unittest.cpp
        ./loop_ascir_lowerer_pruner_unittest.cpp
        ./loop_lowering_manager_asc_backend_unittest.cpp
        ./loop_lowering_manager_lowering_strategy_unittest.cpp
        ./loop_lowering_manager_node_lowering_unittest.cpp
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

target_link_libraries(autofuse_ut
        autofusion
        ascend_ir
        graph_base
        graph
        metadef_headers
        GTest::gtest
        )
