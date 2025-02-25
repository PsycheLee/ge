add_library(autoschedule OBJECT
    tiling_group.cpp
    autoschedule.cpp)
target_compile_options(autoschedule PRIVATE -fPIC)

target_include_directories(autoschedule PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(autoschedule
    graph
    ascir
    slog
    graph_base)
