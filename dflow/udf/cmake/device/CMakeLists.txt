cmake_minimum_required(VERSION 3.16)
project (udf_device)

set(CMAKE_CXX_STANDARD 17)

set(PRODUCT_SIDE device)

if (NOT DEFINED CMAKE_MODULE_PATH)
    set(CMAKE_MODULE_PATH
        ${TOP_DIR}/cmake/modules
    )
endif()

if (NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH
        ${ASCEND_3RD_LIB_PATH}/protoc
        ${ASCEND_3RD_LIB_PATH}/protobuf_static
        ${ASCEND_3RD_LIB_PATH}/ascend_protobuf
        ${ASCEND_3RD_LIB_PATH}/ascend_protobuf_static
        ${ASCEND_INSTALL_PATH}/
        ${ASCEND_INSTALL_PATH}/include
    )
endif()

if (NOT DEFINED DEV_FIND_LIB_PATHS)
    set(DEV_FIND_LIB_PATHS
        ${ASCEND_INSTALL_PATH}/
    )
endif()

if (NOT DEFINED CMAKE_INCLUDE_PATH) 
    set(CMAKE_INCLUDE_PATH  ${ASCEND_INSTALL_PATH}/include ${ASCEND_INSTALL_PATH})
endif()

include(func.cmake)
include(${TOP_DIR}/cmake/intf_pub_linux.cmake)
include(protobuf.cmake)
include(seccomp.cmake)
include(Findaicpu.cmake)
include(Findhccl.cmake)
include(Findmmpa.cmake)
include(Findslog.cmake)
include(Findsecurec.cmake)
include(${TOP_DIR}/cmake/air_headers.cmake)
include(${TOP_DIR}/cmake/modules/Findmetadef.cmake)

add_subdirectory(${TOP_DIR}/dflow/udf ${CMAKE_BINARY_DIR}/udf_device)

install(TARGETS flow_func reader_writer udf_profiling built_in_flowfunc udf_executor udf_dump
    LIBRARY DESTINATION runtime/lib64
    RUNTIME DESTINATION runtime/bin
)

install(TARGETS flow_func
    LIBRARY DESTINATION device/lib64
)

install(CODE "
    message(STATUS \"Creating flat tar package in ${CMAKE_INSTALL_PREFIX}...\")
    execute_process(
        COMMAND tar czf \"${CMAKE_INSTALL_PREFIX}/udf-device.tar.gz\"
            -C \"${CMAKE_INSTALL_PREFIX}\" runtime
    )
")
