add_subdirectory(depends/slog)
add_subdirectory(depends/trace)
add_subdirectory(depends/runtime)
add_subdirectory(framework)
add_subdirectory(st)
add_subdirectory(ut)

include(CMakePrintHelpers)
message(STATUS "Variables in project:")
cmake_print_variables(CMAKE_PREFIX_PATH)
cmake_print_variables(INSTALL_BASE_DIR)
cmake_print_variables(ENABLE_OPEN_SRC)

if (ENABLE_OPEN_SRC)
    find_package(SymEngine CONFIG REQUIRED)
    find_package(Boost CONFIG REQUIRED)
    find_package(json MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(slog MODULE REQUIRED)
    find_package(mmpa MODULE REQUIRED)
    find_package(runtime MODULE REQUIRED)
    find_package(atrace MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(ascend_protobuf_static MODULE REQUIRED)
endif ()
####################################common############################################
set(COMMON_DIR ${CODE_ROOT_DIR}/common)
file(GLOB_RECURSE CODEGEN_COMMON_SRCS CONFIGURE_DEPENDS "${COMMON_DIR}/*.cpp" "${COMMON_DIR}/*.cc")
add_library(ascgen_common SHARED
        ${CODEGEN_COMMON_SRCS}
)

target_include_directories(ascgen_common PUBLIC
        ${COMMON_DIR}
        ${CMAKE_BINARY_DIR}/ascir_builtin_ops
)

if (ENABLE_OPEN_SRC)
    target_link_libraries(ascgen_common PUBLIC
            -lgcov
            graph
            ascir
            aihac_symbolizer
            mmpa
            c_sec
            slog
            runtime_stub
            atrace
            ascend_protobuf
            aihac_ir_register
    )
else ()
    target_link_libraries(ascgen_common PUBLIC
            $<BUILD_INTERFACE:intf_pub_cxx17>
            $<BUILD_INTERFACE:mmpa_headers>
            $<BUILD_INTERFACE:msprof_headers>
            $<BUILD_INTERFACE:slog_headers>
            $<BUILD_INTERFACE:runtime_headers>
            $<BUILD_INTERFACE:atrace_headers>
            mmpa
            c_sec
            slog
            atrace
            graph
            json
            ascend_protobuf
            aihac_ir_register
    )
endif ()

#####################################att###########################################
SET(ENABLE_SYMENGINE "on")

set(ATT_DIR ${CODE_ROOT_DIR}/att)

file(GLOB SOURCES
    ${ATT_DIR}/generator/preprocess/*.cpp
    ${ATT_DIR}/generator/solver_pass/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/axes_reorder_solver/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/general_solver/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/golden_solver/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/l0_solver/*.cpp
    ${ATT_DIR}/generator/solver_pass_gen/l2_solver/*.cpp
    ${ATT_DIR}/generator/extra_info_gen/*.cpp
    ${ATT_DIR}/generator/decision_tree/cache_gen/*.cpp
    ${ATT_DIR}/generator/generator_utils/*.cpp
    ${ATT_DIR}/generator/tiling_data_gen/*.cpp
    ${ATT_DIR}/generator/tiling_option_generator/*.cpp
    ${ATT_DIR}/generator/decision_tree/*.cpp
    ${ATT_DIR}/util/*.cpp
    ${ATT_DIR}/gen_model_info/axes_priority_reg/*.cpp
    ${ATT_DIR}/gen_model_info/api_perf_register/v1/*.cpp
    ${ATT_DIR}/gen_model_info/api_perf_register/v2/*.cpp
    ${ATT_DIR}/gen_model_info/api_perf_register/utils/*.cpp
    ${ATT_DIR}/gen_model_info/api_perf_register/*.cpp
    ${ATT_DIR}/gen_model_info/expr_gen/*.cpp
    ${ATT_DIR}/gen_model_info/parser/*.cpp
    ${ATT_DIR}/gen_model_info/pass/*.cpp
    ${ATT_DIR}/gen_model_info/reuse_group_utils/*.cpp
    ${ATT_DIR}/gen_model_info/*.cpp
    ${ATT_DIR}/gen_model_info/axes_priority_reg/*.cpp
    ${ATT_DIR}/gen_model_info/api_tiling_gen/*.cpp
    ${ATT_DIR}/gen_model_info/api_tiling_gen/api/*.cpp
    ${ATT_DIR}/gen_model_info/sketch_gen/*.cpp
    ${ATT_DIR}/gen_tiling_impl.cpp
    ${ATT_DIR}/dtree/*.cpp
    ${CODEGEN_COMMON_SRCS}
    )


add_library(att SHARED
        ${ATT_DIR}/generator/axes_reorder_tiling_code_gen_impl.cpp
        ${ATT_DIR}/generator/high_perf_tiling_code_gen_impl.cpp
        ${ATT_DIR}/generator/golden_tiling_code_gen_impl.cpp
        ${ATT_DIR}/generator/tiling_code_gen_impl.cpp
        ${ATT_DIR}/generator/tiling_code_generator.cpp
        ${SOURCES}
)

add_dependencies(att ascir_builtin_ops_header)
target_include_directories(att PRIVATE
        ${ATT_DIR}/../
        ${ATT_DIR}
        ${ATT_DIR}/../common
        ${ATT_DIR}/../inc/
        ${ATT_DIR}/base
        ${ATT_DIR}/util
        ${ATT_DIR}/common_utils
        ${ATT_DIR}/generator
        ${ATT_DIR}/generator/preprocess
        ${ATT_DIR}/generator/solver_pass_gen
        ${ATT_DIR}/ascir
        ${ATT_DIR}/ascir/generator
        ${ATT_DIR}/gen_model_info
        ${ASCEND_INSTALL_PATH}/include
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        ${CMAKE_BINARY_DIR}/ascir_builtin_ops
        )

add_definitions(-DFORMULAS_PERF)

target_compile_options(att PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -Werror
)

target_link_options(att PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(att PRIVATE
        -lgcov
        symengine
        Boost::boost
        json
        aihac_ir
        aihac_symbolizer
        graph_base
        graph
        error_manager
        ascend_protobuf
        ge_log_utils
        ascir_builtin_ops
        runtime_stub
)

if (DEFINED ENABLE_OPEN_SRC)
    target_link_libraries(att PUBLIC
            $<BUILD_INTERFACE:mmpa_headers>
            $<BUILD_INTERFACE:slog_headers>
            $<BUILD_INTERFACE:runtime_headers>
            mmpa
            slog
            atrace
    )
endif ()

########################################codegen########################################
set(CODEGEN_DIR ${CODE_ROOT_DIR}/codegen)
add_library(codegen SHARED
    ${CODEGEN_DIR}/codegen_kernel.cpp
    ${CODEGEN_DIR}/codegen_tiling.cpp
    ${CODEGEN_DIR}/codegen_tiling_data.cpp
    ${CODEGEN_DIR}/codegen_infershape.cpp
    ${CODEGEN_DIR}/codegen.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_api_call_utils.cpp
    ${CODEGEN_DIR}/reg_api_call/concat_reg_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_store_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_load_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_broadcast_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_gather_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_nddma_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/leaky_relu_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/axpy_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/clip_by_value_api_call.cpp
    ${CODEGEN_DIR}/api_call/broadcast/broadcast_api_call.cpp
    ${CODEGEN_DIR}/api_call/gather/gather_api_call_base.cpp
    ${CODEGEN_DIR}/api_call/gather/gather_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/pow_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/pad_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/binary_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/binary_api_call_v2.cpp
    ${CODEGEN_DIR}/api_call/transpose/transpose_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/binary_tmp_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/unary_api_tmp_v2_call.cpp
    ${CODEGEN_DIR}/api_call/datacopy/load_api_call.cpp
    ${CODEGEN_DIR}/api_call/datacopy/store_api_call.cpp
    ${CODEGEN_DIR}/api_call/utils/api_call_utils.cpp
    ${CODEGEN_DIR}/api_call/concat/concat_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/where_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/rsqrt_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/logical_not_api_call.cpp
    ${CODEGEN_DIR}/api_call/reduce/reduce_api_call_base.cpp
    ${CODEGEN_DIR}/api_call/reduce/reduce_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/reg_reduce_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/cast_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/unary_bitwidth_change_api_call.cpp
    ${CODEGEN_DIR}/reg_api_call/unary_bitwidth_change_api_call_v2.cpp
    ${CODEGEN_DIR}/api_call/elewise/compare_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/neg_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/remove_pad_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/unary_api_call.cpp
    ${CODEGEN_DIR}/api_call/elewise/unary_tmp_api_call.cpp
    ${CODEGEN_DIR}/vec_func_call/vec_func_call.cpp
    ${CODEGEN_DIR}/vec_func_call/vf_loop.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_api_call.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_load_api_call.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_store_api_call.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_cast_api_call.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_leaky_relu_api_call.cpp
    ${CODEGEN_DIR}/micro_api_call/micro_scalar_broadcast_api_call.cpp
    )

set(CMAKE_LIBRARY_PATH "${CMAKE_LIBRARY_PATH};${CODE_ROOT_DIR}/att/build")

message("metadef dir: " ${METADEF_DIR})
target_include_directories(codegen PUBLIC
    ${CODEGEN_DIR}
    ${CODEGEN_DIR}/api_call
    ${CODEGEN_DIR}/reg_api_call
    ${CODEGEN_DIR}/micro_api_call
    ${CODEGEN_DIR}/vec_func_call
    ${CODE_ROOT_DIR}/common
    ${CODE_ROOT_DIR}/att
    ${CODE_ROOT_DIR}/common
    ${CODE_ROOT_DIR}/tests/depends/runtime/src
)

if (ENABLE_OPEN_SRC)
    target_link_libraries(codegen PUBLIC
        -lgcov
        graph
        ascir
        ascgen_common
        aihac_symbolizer
        error_manager
        att
        json
        ascendc_api_extend
        ascendc_api_regbase_extend
    )
else ()
    target_link_libraries(codegen PUBLIC
        $<BUILD_INTERFACE:mmpa_headers>
        $<BUILD_INTERFACE:msprof_headers>
        $<BUILD_INTERFACE:slog_headers>
        $<BUILD_INTERFACE:runtime_headers>
        $<BUILD_INTERFACE:atrace_headers>
        mmpa
        c_sec
        slog
        atrace
        ascend_protobuf
        graph
        json
        ascendc_api_extend
        ascendc_api_regbase_extend
    )
endif ()

######################################optimize##########################################
set(OPTIMIZE_DIR ${CODE_ROOT_DIR}/optimize)
file(GLOB_RECURSE SOURCES "${OPTIMIZE_DIR}/*.cpp")

add_library(optimize SHARED
        ${SOURCES}
)

target_include_directories(optimize PUBLIC
        ${OPTIMIZE_DIR}
        ${CODE_ROOT_DIR}
        ${CODE_ROOT_DIR}/autofuse
)

target_compile_options(optimize PRIVATE -fPIC -Werror -fno-common -Wextra -Wfloat-equal -O2)

if (ENABLE_OPEN_SRC)
    target_link_libraries(optimize PUBLIC
            -lgcov
            ascir
            ascgen_common
            graph
            ascir
            slog
            runtime_stub
            error_manager
            atrace
            graph_base
            ascir_builtin_ops
    )
else ()
    target_link_libraries(optimize PUBLIC
            graph
            slog
            atrace
            graph_base
            c_sec
    )
endif ()

######################################autofuse##########################################
set(AUTOFUSE_DIR ${CODE_ROOT_DIR}/autofuse)
file(GLOB_RECURSE AUTOFUSE_SOURCES "${AUTOFUSE_DIR}/*.cpp")

add_library(autofuse SHARED
   ${AUTOFUSE_SOURCES}
)
target_compile_definitions(autofuse PRIVATE
        PROTOBUF_INLINE_NOT_IN_HEADERS=0
        google=ascend_private
)

target_include_directories(autofuse PUBLIC
    ${AUTOFUSE_DIR}
    ${CODE_ROOT_DIR}
    ${CODE_ROOT_DIR}/autofuse
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
)

target_compile_options(autofuse PRIVATE -fPIC -Werror -fno-common -Wextra -Wfloat-equal -O2)

if (ENABLE_OPEN_SRC)
    target_link_libraries(autofuse PUBLIC
        -lgcov
        slog_headers
        mmpa_headers
        metadef_headers
        ascir_ops_headers
        ascend_protobuf
        c_sec
        json
        atrace
        slog
        error_manager
        graph_base
        graph
        aihac_symbolizer
        ascgen_common
        codegen
        optimize
        runtime_stub
    )
else ()
    target_link_libraries(autofuse PUBLIC
        graph
        slog
        atrace_share
        graph_base
        slog_headers
        mmpa_headers
        metadef_headers
        ascir_ops_headers
        atrace_headers
        error_manager
        ascend_protobuf
        c_sec
        json
        aihac_symbolizer
        aihac_codegen
        runtime_headers
    )
endif ()

####################################pyautofuse############################################
set(PYAUTOFUSE_DIR ${CODE_ROOT_DIR}/compiler/py_module/)

Python3_add_library(pyautofuse MODULE
        ${PYAUTOFUSE_DIR}/pyascir.cpp
        ${PYAUTOFUSE_DIR}/pyascir_types.cpp
        ${PYAUTOFUSE_DIR}/pyascir_common_utils.cpp
        ${PYAUTOFUSE_DIR}/pyautofuse.cpp
)
target_compile_options(pyautofuse PRIVATE -Wno-error=variadic-macros)
target_include_directories(pyautofuse PRIVATE
        ${CODE_ROOT_DIR}
        ${CODE_ROOT_DIR}/optimize
        ${CODE_ROOT_DIR}/codegen
        ${CODE_ROOT_DIR}/autofuse
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
)
target_compile_definitions(pyautofuse PRIVATE
        google=ascend_private
)
if (ENABLE_OPEN_SRC)
    target_link_libraries(pyautofuse PUBLIC
            -Wl,--no-as-needed
            $<BUILD_INTERFACE:ascir_ops_headers>
            $<BUILD_INTERFACE:runtime_headers>
            atrace
            ascgen_common
            att
            codegen
            autofuse
            aihac_ir
            ascend_protobuf
            json
            graph
            graph_base
            runtime_stub
    )
else ()
    target_link_libraries(pyautofuse PRIVATE
            $<BUILD_INTERFACE:atrace_headers>
            $<BUILD_INTERFACE:ascir_ops_headers>
            $<BUILD_INTERFACE:c_sec_headers>
            $<BUILD_INTERFACE:slog_headers>
            atrace_share
            ascgen_common
            att
            codegen
            aihac_autofusion
            aihac_ir
            ascend_protobuf
            json
            graph
            graph_base
            slog
    )
endif ()
if (ENABLE_OPEN_SRC)
    target_compile_options(att PRIVATE -g --coverage -fprofile-arcs -ftest-coverage)
    target_compile_options(optimize PRIVATE -g --coverage -fprofile-arcs -ftest-coverage)
    target_compile_options(ascgen_common PUBLIC -g --coverage -fprofile-arcs -ftest-coverage)
    target_compile_options(codegen PUBLIC -g --coverage -fprofile-arcs -ftest-coverage)
    target_compile_options(pyautofuse PUBLIC -g --coverage -fprofile-arcs -ftest-coverage)
endif ()
