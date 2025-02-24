add_subdirectory(autoschedule)

add_library(optimize SHARED
    optimize.cpp
    ascbcnode_unfolder.cpp
    )
target_include_directories(optimize PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    )
target_link_libraries(optimize PUBLIC
    ascir
    autoschedule
    ascgen_log
    )
