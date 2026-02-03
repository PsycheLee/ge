file(GLOB_RECURSE EAGER_GRAPH_BUILDER CONFIGURE_DEPENDS "*.cc")
file(GLOB_RECURSE ES_OPS_SOURCES CONFIGURE_DEPENDS "es_ops/*.cpp")

add_library(eager_graph_builder STATIC ${EAGER_GRAPH_BUILDER} ${ES_OPS_SOURCES})

target_compile_options(eager_graph_builder PRIVATE ${AIR_COMMON_COMPILE_OPTION})

target_include_directories(eager_graph_builder PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}
        ${CMAKE_CURRENT_LIST_DIR}/es_ops
)

target_link_libraries(eager_graph_builder PRIVATE
        intf_pub
        cce_headers
        slog_headers
        mmpa_headers
        metadef_headers
        c_sec
        graph
        graph_base
        error_manager
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
)

add_library(eager_graph_builder_lib INTERFACE)
target_link_libraries(eager_graph_builder_lib INTERFACE eager_graph_builder)
target_include_directories(eager_graph_builder_lib INTERFACE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/es_ops)
