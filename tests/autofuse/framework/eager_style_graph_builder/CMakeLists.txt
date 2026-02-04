if(NOT TARGET eager_graph_builder)
    get_filename_component(FRAMEWORK_ESB_DIR 
        "${CMAKE_CURRENT_LIST_DIR}/../../../framework/eager_style_graph_builder" 
        ABSOLUTE)
    
    if(EXISTS "${FRAMEWORK_ESB_DIR}/CMakeLists.txt")
        add_subdirectory("${FRAMEWORK_ESB_DIR}" "${CMAKE_BINARY_DIR}/tests/framework/eager_style_graph_builder")
    else()
        message(FATAL_ERROR "[ES Autofuse] Could not find ${FRAMEWORK_ESB_DIR}/CMakeLists.txt")
    endif()
endif()
message(STATUS "[ES Autofuse] Using eager_graph_builder from tests/framework")
