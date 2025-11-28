file(GLOB_RECURSE ES_SHOWCASE CONFIGURE_DEPENDS "*.cpp")
add_library(es_showcase OBJECT ${ES_SHOWCASE})
target_link_libraries(es_showcase PUBLIC es_all ${GRAPH_LIB} ${GRAPH_BASE_LIB})
target_compile_options(es_showcase PRIVATE -g -O0)