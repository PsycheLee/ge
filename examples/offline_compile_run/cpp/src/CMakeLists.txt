file(GLOB_RECURSE OFFLINE_GRAPH_SRC CONFIGURE_DEPENDS "*.cpp")
add_library(offline_graph_showcase OBJECT ${OFFLINE_GRAPH_SRC})
target_link_libraries(offline_graph_showcase PUBLIC es_all graph graph_base c_sec)
target_compile_options(offline_graph_showcase PRIVATE -g -O0)
