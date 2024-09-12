add_library(ascir_meta SHARED
        ascir_utils.cpp
        ascir.cpp
        cg_utils.cpp
        )
target_include_directories(ascir_meta PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${INSTALL_BASE_DIR}/include/metadef/external
        ${INSTALL_BASE_DIR}/include/metadef/graph
        ${INSTALL_BASE_DIR}/include/metadef
        ${INSTALL_BASE_DIR}/include/metadef/graph/utils
        )
target_link_options(ascir_meta PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        -L ${INSTALL_BASE_DIR}/lib
        )

target_link_libraries(ascir_meta PUBLIC
        graph graph_base
)
