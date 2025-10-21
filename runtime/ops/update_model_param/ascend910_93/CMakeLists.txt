project(UpdateModelParam_ascend910_93)
 
# 为update_model_param.h设置语言为CXX
set_source_files_properties(
    update_model_param.h PROPERTIES LANGUAGE CXX
)
 
set(tiling_script ${TOP_DIR}/atc/opcompiler/ascendc_compiler/api/impl/adv_api/cmake/scripts/gen_kernel_tiling_data_def.py)
set(TILING_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(tiling_gen_file ${TILING_GEN_DIR}/kernel_tiling/kernel_tiling.h)
set(tiling_data_def_path ${TOP_DIR}/atc/opcompiler/ascendc_compiler/api/include/adv_api)
 
add_custom_command(OUTPUT ${tiling_gen_file}
    COMMAND python3 ${tiling_script} ${tiling_data_def_path} ${tiling_gen_file}
    DEPENDS ${tiling_script} ${tiling_data_def_path})
 
# 添加自定义目标
add_custom_target(runtime_update_model_param_ascend910_93
    COMMAND ${CCEC_PATH}/ccec -c -O3 -x cce -DTILING_KEY_VAR=0UL -Dupdate_model_param=UpdateModelParam
        --cce-disable-kernel-global-attr-check --cce-auto-sync -mllvm -api-deps-filter --cce-aicore-arch=dav-c220-vec
        --cce-aicore-only -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-record-overflow=false -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false -std=c++17
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/api/
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/api/include/
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/interface
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl/aicore/basic_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl/aicore/simt_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl/aicore/simt_api/dav_c310
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl/aicore/micro_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/impl/aicore/micro_api/dav_c310
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/include
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/include/aicore
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/include/aicore/basic_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/include/aicore/simit_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/tikcfw/include/aicore/micro_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/impl
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/impl/basic_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/impl/simt_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/impl/micro_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/include
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/include/basic_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/include/simit_api
        -I${TOP_DIR}/atc/opcompiler/ascendc_compiler/framework/include/micro_api
        -I${TILING_GEN_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/update_model_param.h
        -o ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_0_ascend910_93.o
    COMMAND ${CCEC_PATH}/ld.lld -m aicorelinux -r -Ttext=0
        -x ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_0_ascend910_93.o -static
        -o ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_ascend910_93.o
    COMMAND ${CCEC_PATH}/ld.lld -m aicorelinux -Ttext=0 ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_ascend910_93.o
        -static -o ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_ascend910_93.o
    DEPENDS ${tiling_gen_file}
)
 
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/UpdateModelParam_ascend910_93.o
    DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL
)