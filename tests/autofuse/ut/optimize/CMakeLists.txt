add_library(test_optimize OBJECT
    test_infer_output.cpp
    test_optimizer.cpp
#    test_ascbcnode_unfolder.cpp
    autoschedule/test_tiling_group.cpp
    autoschedule/test_autoschedule.cpp
    autoschedule/test_autoschedule_softmax.cpp
    )
target_link_libraries(test_optimize PRIVATE
    optimize
    ascir
    optimize
    ascend_ir
    ascir_register
    ascgen_common
    graph
    e2e
    GTest::gtest)
