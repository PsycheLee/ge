file(GLOB_RECURSE GTC_SRC_FILES
    expr_gen/*.cpp
    utils/*.cpp
    pass/*.cpp
    *.cpp
    api_perf_register/*.cpp
    inc/*.cpp
)

add_library(gen_model_info SHARED)

target_compile_options(gen_model_info PUBLIC -g)
target_sources(gen_model_info
        PRIVATE
        ${GTC_SRC_FILES}
)

target_include_directories(gen_model_info PUBLIC 
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
)

get_filename_component(PARENT_DIR ${CMAKE_CURRENT_SOURCE_DIR} DIRECTORY)
target_include_directories(gen_model_info PUBLIC ${PARENT_DIR})

target_link_libraries(gen_model_info
    register
    graph graph_base gert
    exe_graph
    slog nlohmann_json mmpa c_sec)

include_directories(${Python3_INCLUDE_DIRS})
link_directories(${Python3_LIBRARY_DIRS})
add_definitions(${Python3_DEFINITIONS})
target_link_libraries(gen_model_info ${Python3_LIBRARIES})