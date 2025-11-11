add_library(op_compile_adapter_headers INTERFACE)
target_include_directories(op_compile_adapter_headers INTERFACE
    $<BUILD_INTERFACE:${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc>
    $<BUILD_INTERFACE:${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine>
    #$<BUILD_INTERFACE:${AIR_CODE_DIR}/asl/aoetools/opat/auto_tune/repository_manager_cpp>
    $<INSTALL_INTERFACE:include>
    $<INSTALL_INTERFACE:include/opcompiler>
    $<INSTALL_INTERFACE:include/opcompiler/tensor_engine>
)

file(GLOB OP_COMPILE_ADAPTER_SRC_CPP RELATIVE ${CMAKE_CURRENT_LIST_DIR}
     "common/*.cc"
     "cache/*.cc"
     "binary/*.cc"
     "compile/*.cc"
     "file_handle/*.cc"
     "dfxinfo_manager/*.cc"
     "assemble_json/*.cc"
     "python_adapter/*.cc"
     "api/*.cc"
    )

add_library(op_compile_adapter SHARED
    ${OP_COMPILE_ADAPTER_SRC_CPP}
    )

target_include_directories(op_compile_adapter PRIVATE
  ${HI_PYTHON_INC}
  ${CMAKE_CURRENT_LIST_DIR}
  ${NN_ENG_DIR}/utils/
  )

target_compile_options(op_compile_adapter PRIVATE
  -Werror -O2 -fPIC
  -fno-common
  -fno-strict-aliasing
  )

target_compile_definitions(op_compile_adapter PRIVATE
      google=ascend_private
    )

target_link_libraries(op_compile_adapter
    PRIVATE
        intf_pub
        #slog_headers
        metadef_headers
        msprof_headers
        runtime_headers
        # tensor_engine_headers
        # opat_headers
        graph
        register
        static_mmpa
        # slog
        unified_dlog
        c_sec
        json
        error_manager
        # cann_kb
        atrace_share
    PUBLIC
        op_compile_adapter_headers
)

# # install_package(
# #     PACKAGE opcompiler
# #     TARGETS op_compile_adapter op_compile_adapter_headers
# #     FILES   ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/op_compile_adapter/source/inc/op_compile_adapter_check.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/op_compile_adapter/source/inc/op_compile_adapter_log.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/op_compile_adapter/source/inc/op_compile_adapter_util_constants.h
# #     DESTINATION ${INSTALL_INCLUDE_DIR}/opcompiler
# #     FILES   ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/fusion_api.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/fusion_types.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/fusion_constants.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/tbe_op_info.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/tbe_attr_value.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/tbe_op_tensor.h
# #             ${AIR_CODE_DIR}/air/compiler/graphcompiler/engines/nneng/inc/tensor_engine/tbe_op_param.h
# #     DESTINATION ${INSTALL_INCLUDE_DIR}/opcompiler/tensor_engine
# # )
