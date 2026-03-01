/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "common/om2/codegen/program_generator.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "framework/common/taskdown_common.h"
#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"
#include "ge_runtime_stub/include/faker/aicore_taskdef_faker.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace {
GeRootModelPtr CreateGeRootModelWithAicoreOp() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("Add",
                      gert::AiCoreTaskDefFaker("add_stub").ArgsFormat("{i_instance0*}{i_instance1*}{o_instance0*}"))
          .FakeTbeBin({"Add"})
          .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if ((op_desc->GetType() == DATA)) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  std::cout << ge_model->GetModelTaskDefPtr()->DebugString() << std::endl;

  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithAicpuOp() {
  auto graph = gert::ShareGraph::Aicpu4thGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  gert::AiCpuCCTaskDefFaker aicpu_task_def_faker;
  auto ge_root_model = builder.AddTaskDef("Add", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .BuildGeRootModel();

  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if ((op_desc->GetType() == DATA)) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  std::cout << ge_model->GetModelTaskDefPtr()->DebugString() << std::endl;

  return ge_root_model;
}

void InitRuntimeParams(const GeModelPtr &ge_model, Om2RuntimeParam &runtime_param) {
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, runtime_param.mem_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, runtime_param.weight_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_STREAM_NUM, runtime_param.stream_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_NOTIFY_NUM, runtime_param.notify_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_EVENT_NUM, runtime_param.event_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_LABEL_NUM, runtime_param.label_num);
}

Status CreateTaskCodeGenerators(const ge::GeModelPtr &ge_model,
                                std::vector<TaskCodeGeneratorPtr> &task_code_generator_list) {
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  task_code_generator_list.resize(task_size);
  for (size_t i = 0UL; i < task_size; ++i) {
    domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
    auto task_type = static_cast<ModelTaskType>(task_def->type());
    auto &task_code_generator = task_code_generator_list.at(i);
    task_code_generator = TaskCodeGeneratorFactory::Instance().Create(task_type);
    GE_ASSERT_NOTNULL(task_code_generator, "Failed to create task code generator from type %d, task index %zu",
                      task_def->type(), i);
    GELOGD("[OM2] TaskCodeGenerator for type %d is successfully created.", task_type);
  }
  return SUCCESS;
}



void EmitCodeFromNodes(const std::vector<AstNode *> &nodes, std::stringstream &output) {
  CppEmitter emitter;
  for (const auto *node : nodes) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
}

Status BuildOm2CodegenContext(Om2CodegenContext &context, bool isAicpu = false) {
//  auto ge_root_model = CreateGeRootModel();
  GeRootModelPtr ge_root_model;
  if (!isAicpu) {
    ge_root_model = CreateGeRootModelWithAicoreOp();
  } else {
    ge_root_model = CreateGeRootModelWithAicpuOp();
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty(), "[OM2] No subgraphs found in ge_root_model");
  auto &ge_model = name_to_ge_model.begin()->second;
  context.ge_model = ge_model;
  InitRuntimeParams(ge_model, context.runtime_param);
  context.runtime_ws_dir = "/tmp/runtime/";
  GE_ASSERT_SUCCESS(CreateTaskCodeGenerators(ge_model, context.task_code_generator_list));
  return SUCCESS;
}
}  // namespace

class ProgramGeneratorUt : public testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(ProgramGeneratorUt, GenerateCMakeLists_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);

  Program program;
  ASSERT_EQ(GenerateCMakeLists(context, program), SUCCESS);

  auto &cmakelists_nodes = program[static_cast<size_t>(GeneratedFileIndex::kCMakeListsFile)];
  ASSERT_FALSE(cmakelists_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(cmakelists_nodes, output);

    const std::string expected = R"(cmake_minimum_required(VERSION 3.10)
project(g1_om2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")

include_directories(
  ${CANN_ROOT}/include
  ${CANN_ROOT}/pkg_inc
  ${CANN_ROOT}/pkg_inc/runtime
  ${CANN_ROOT}/pkg_inc/runtime/runtime
  ${CANN_ROOT}/pkg_inc/profiling
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set(SRC_FILES
  g1_resources.cpp
  g1_kernel_reg.cpp
  g1_load_and_run.cpp
  g1_args_manager.cpp
)

add_library(g1_om2 SHARED ${SRC_FILES})

target_link_directories(g1_om2 PRIVATE
  ${CANN_ROOT}/lib64
)

target_link_libraries(g1_om2 PRIVATE
  ascendcl
  runtime
)

target_link_options(g1_om2 PRIVATE
  -Wl,--no-as-needed
))";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ProgramGeneratorUt, GenerateResourcesSource_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);

  Program program;
  ASSERT_EQ(GenerateResourcesSource(context, program), SUCCESS);

  auto &resources_nodes = program[static_cast<size_t>(GeneratedFileIndex::kResourcesFile)];
  ASSERT_FALSE(resources_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(resources_nodes, output);
  const std::string expected = R"(#include "g1_interface.h"

namespace om2 {
Om2Model::Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void *host_weight_mem_ptr, uint64_t *session_id)
  : host_weight_mem_ptr_(host_weight_mem_ptr), session_id_(session_id), kernel_id_(0) {
  for (size_t i = 0; i < bin_num; ++i) {
    bin_info_map_[std::string(bin_files[i])] = BinDataInfo{bin_data[i], bin_size[i]};
  }
  stream_list_.resize(1);
}

Om2Model::~Om2Model() {
  (void)ReleaseResources();
}
aclError Om2Model::InitResources() {
  // 1. 创建 model
  OM2_CHK_STATUS(aclmdlRIBuildBegin(&model_handle_, 0));

  // 2. 申请内存
  OM2_CHK_STATUS(aclrtMallocAlign32(&total_dev_mem_ptr_, 0, ACL_MEM_MALLOC_HUGE_FIRST));
  OM2_CHK_STATUS(aclrtMallocAlign32(&total_weight_mem_ptr_, 0, ACL_MEM_MALLOC_HUGE_FIRST));

  // 3. 下沉权重
  OM2_CHK_STATUS(aclrtMemcpy(total_weight_mem_ptr_, 0, host_weight_mem_ptr_, 0, ACL_MEMCPY_HOST_TO_DEVICE));

  // 4. 创建其他资源
  // 创建下沉Stream并绑定模型
  uint32_t stream0_flag = ACL_STREAM_PERSISTENT;
  OM2_CHK_STATUS(aclrtCreateStreamWithConfig(&stream_list_[0], 0, stream0_flag));
  OM2_CHK_STATUS(aclmdlRIBindStream(model_handle_, stream_list_[0], ACL_MODEL_STREAM_FLAG_HEAD));

  is_stream_list_bind_ = true;
  args_table_.Init();
  return ACL_SUCCESS;
}

aclError Om2Model::ReleaseResources() {

  if (is_stream_list_bind_) {
    for (auto stream : stream_list_) {
      OM2_CHK_STATUS(aclmdlRIUnbindStream(model_handle_, stream));
    }
  }
  for (auto stream : stream_list_) {
    OM2_CHK_STATUS(aclrtDestroyStream(stream));
  }

  OM2_CHK_STATUS(aclmdlRIDestroy(model_handle_));
  OM2_CHK_STATUS(aclrtFree(total_dev_mem_ptr_));
  OM2_CHK_STATUS(aclrtFree(total_weight_mem_ptr_));
  for (int i = 0; i < dev_ext_info_mem_ptrs_.size(); i++) {
    if (dev_ext_info_mem_ptrs_[i] != nullptr) {
      OM2_CHK_STATUS(aclrtFree(dev_ext_info_mem_ptrs_[i]));
    }
  }
  return ACL_SUCCESS;
}

} // namespace om2)";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ProgramGeneratorUt, GenerateInterfaceHeader_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);

  Program program;
  ASSERT_EQ(GenerateInterfaceHeader(context, program), SUCCESS);

  auto &header_nodes = program[static_cast<size_t>(GeneratedFileIndex::kInterfaceHeaderFile)];
  ASSERT_FALSE(header_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(header_nodes, output);
  const std::string expected = R"(#include <iostream>
#include <cstddef>
#include <ctime>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <functional>
#include <cstdint>
#include <type_traits>

#include "securec.h"
#include "acl/acl.h"
#include "acl/acl_base.h"
#include "exe_graph/runtime/tensor.h"

#define OM2_CHK_STATUS(expr, ...)            \
do {                                       \
  const aclError _chk_status = (expr);     \
  if (_chk_status != ACL_SUCCESS) {        \
    return _chk_status;                    \
  }                                        \
} while (false)

#define OM2_CHK_NOTNULL(ptr, ...)            \
do {                                       \
  if ((ptr) == nullptr) {                  \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define OM2_CHK_TRUE(expr, ...)              \
do {                                       \
  if (!(expr)) {                           \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define GET_ADDR(mem_ptr, offset)   \
(reinterpret_cast<void *>(                 \
  reinterpret_cast<uintptr_t>(mem_ptr) +   \
  static_cast<uintptr_t>(offset)))

#define OM2_MAKE_GUARD(var, callback) const ::om2::ScopeGuard const_guard_##var(callback)

template<typename T>
inline T *PtrAdd(T *const ptr, const size_t max_buf_len, const size_t idx) {
  if ((ptr != nullptr) && (idx < max_buf_len)) {
    return reinterpret_cast<T *>(ptr + idx);
  }
  return nullptr;
}
template<typename TI, typename TO>
inline TO *PtrToPtr(TI *const ptr) {
  return reinterpret_cast<TO *>(ptr);
}
inline uint64_t PtrToValue(const void *const ptr) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
}
inline void *ValueToPtr(const uint64_t value) {
  return reinterpret_cast<void *>(static_cast<uintptr_t>(value));
}

template<typename... Args>
inline std::vector<uint64_t> FlattenHostArgs(Args&&... args) {
  std::vector<uint64_t> buf;
  auto append_arg = [&](auto&& arg) {
    using T = std::decay_t<decltype(arg)>;
    if constexpr (std::is_pointer_v<T>) {
      buf.push_back(reinterpret_cast<uint64_t>(arg));
    } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
      for (auto d : arg) buf.push_back(static_cast<uint64_t>(d));
    } else if constexpr (std::is_integral_v<T>) {
      buf.push_back(static_cast<uint64_t>(arg));
    } else {
      static_assert(sizeof(T) == 0, "Unsupported type in FlattenHostArgs");
    }
  };
  (append_arg(std::forward<Args>(args)), ...);
  return buf;
}

namespace om2 {
constexpr int32_t INPUT_NUM = 2;
constexpr int32_t OUTPUT_NUM = 1;
typedef void *Om2ModelHandle;
typedef void *GeTensorHandle;

struct BinDataInfo {
  const void *data;
  size_t size;
};
struct AicpuParamHead {
  uint32_t length;
  uint32_t ioAddrNum;
  uint32_t extInfoLength;
  uint64_t extInfoAddr;
};
struct AicpuSessionInfo {
  uint64_t sessionId;
  uint64_t kernelId;
  bool sessFlag;
};
struct ArgsInfo {
  void *host_addr;
  void *dev_addr;
  size_t size;
};

class ScopeGuard {
 public:
  // Noncopyable
  ScopeGuard(const ScopeGuard &) = delete;
  ScopeGuard &operator=(const ScopeGuard &) = delete;

  explicit ScopeGuard(const std::function<void()> &on_exit_scope)
      : on_exit_scope_(on_exit_scope) {}

  ~ScopeGuard() {
    if (on_exit_scope_) {
      try {
        on_exit_scope_();
      } catch (std::bad_function_call &) {
      } catch (...) {
      }
    }
  }

 private:
  std::function<void()> on_exit_scope_;
};
class Om2ArgsTable {
 public:
  Om2ArgsTable() = default;
  ~Om2ArgsTable();
  aclError Init();
  ArgsInfo *GetArgsInfo(size_t index);
  void *GetDevArgAddr(size_t offset);
  void *GetHostArgAddr(size_t offset);
  aclError CopyArgsToDevice();
 private:
  int64_t args_size_;
  std::vector<ArgsInfo> args_info_;
  std::vector<uint8_t> host_args_;
  void *dev_args_;
  std::vector<void *> iow_args_addrs_;
};

class Om2Model {
 public:
  Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void *host_weight_mem_ptr, uint64_t *session_id);
  ~Om2Model();
  aclError InitResources();
  aclError RegisterKernels();
  aclError Load();
  aclError Run(size_t input_count, void **input_data, size_t output_count, void **output_data);
  aclError RunAsync(aclrtStream &exe_stream, size_t input_count, void **input_data, size_t output_count, void **output_data);
  aclError ReleaseResources();
 private:
  void *host_weight_mem_ptr_;
  aclmdlRI model_handle_;
  std::vector<aclrtStream> stream_list_;
  void *total_dev_mem_ptr_;
  void *total_weight_mem_ptr_;
  bool is_stream_list_bind_;
  std::unordered_map<std::string, BinDataInfo> bin_info_map_;
  Om2ArgsTable args_table_;
  uint64_t *session_id_;
  uint64_t kernel_id_;
  std::vector<void *> dev_ext_info_mem_ptrs_;
};

} // namespace om2
#ifdef __cplusplus
extern "C" {
#endif

aclError Om2ModelCreate(om2::Om2ModelHandle* model_handle, const char** bin_files, const void ** bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr, uint64_t *session_id);
aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, aclrtStream stream, int input_count, void **input_data, int output_count, void **output_data);
aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, int input_count, void **input_data, int output_count, void **output_data);
aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle);

#ifdef __cplusplus
}
#endif
)";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ProgramGeneratorUt, GenerateLoadAndRunSource_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);
  context.func_handle_indices["name"] = 0;

  Program program;
  ASSERT_EQ(GenerateLoadAndRunSource(context, program), SUCCESS);

  auto &load_and_run_nodes = program[static_cast<size_t>(GeneratedFileIndex::kLoadingAndRunningFile)];
  ASSERT_FALSE(load_and_run_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(load_and_run_nodes, output);
  const std::string expected = R"(#include "g1_interface.h"

namespace om2 {
namespace {
constexpr const size_t max_launch_cfg_num = 8UL;
constexpr int64_t kDImEndFlag = std::numeric_limits<int64_t>::min();
struct LaunchKernelCfgHolder {
  aclrtLaunchKernelCfg cfg{};
  aclrtLaunchKernelAttr attrs[max_launch_cfg_num];
};

struct LaunchKernelConfig {
  uint8_t schedule_mode{0U};
  aclrtEngineType engine_type{ACL_RT_ENGINE_TYPE_AIC};
  uint32_t block_dim_offset{0U};
  bool is_block_task_prefetch{false};
  bool is_data_dump{false};
  uint16_t time_out{0U};
  uint32_t local_memory_size{0U};
};

void AssembleLaunchConfig(LaunchKernelCfgHolder &holder, const LaunchKernelConfig &launch_config) {
  size_t actual_cfg_num = 0UL;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  holder.attrs[actual_cfg_num].value.schemMode = launch_config.schedule_mode;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
  holder.attrs[actual_cfg_num].value.engineType = launch_config.engine_type;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET;
  holder.attrs[actual_cfg_num].value.blockDimOffset = launch_config.block_dim_offset;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH;
  holder.attrs[actual_cfg_num].value.isBlockTaskPrefetch =
     static_cast<uint8_t>(launch_config.is_block_task_prefetch);
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP;
  holder.attrs[actual_cfg_num].value.isDataDump = static_cast<uint8_t>(launch_config.is_data_dump);
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
  holder.attrs[actual_cfg_num].value.timeout = launch_config.time_out;
  actual_cfg_num++;
  holder.cfg.attrs = &holder.attrs[0];
  holder.cfg.numAttrs = actual_cfg_num;
}

aclError KernelTaskDistribute(const std::vector<uint64_t>& io_addrs, ArgsInfo *args_info, aclrtFuncHandle func_handle,
                              uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
  OM2_CHK_NOTNULL(args_info);
  OM2_CHK_STATUS(memcpy_s(args_info->host_addr, args_info->size, io_addrs.data(), io_addrs.size() * sizeof(uint64_t)));
  OM2_CHK_STATUS(
    aclrtLaunchKernelV2(
      func_handle,
      block_dim,
      args_info->dev_addr,
      args_info->size,
      config,
      stream
    )
  );
  return ACL_SUCCESS;
}
} // namespace
aclError Om2Model::Load() {
  dev_ext_info_mem_ptrs_.resize(0);
  // ============================= add1 ===============================
  auto op2_input0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op2_input1 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op2_output0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  LaunchKernelCfgHolder op2_cfg_holder;
  AssembleLaunchConfig(op2_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
  OM2_CHK_STATUS((KernelTaskDistribute(FlattenHostArgs(op2_input0, op2_input1, op2_output0), args_table_.GetArgsInfo(0), func_handles_[0], 8, stream_list_[0], &op2_cfg_holder.cfg)));

  OM2_CHK_STATUS(aclmdlRIBuildEnd(model_handle_, nullptr));
  return ACL_SUCCESS;
}

aclError Om2Model::RunAsync(
  aclrtStream &exe_stream,
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
  auto dev_input0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_0_tensor = reinterpret_cast<gert::Tensor *>(input_data[0]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(dev_input0_ptr, input_data_0_tensor->GetSize(), input_data_0_tensor->GetAddr(), input_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));
  auto dev_input1_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_1_tensor = reinterpret_cast<gert::Tensor *>(input_data[1]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(dev_input1_ptr, input_data_1_tensor->GetSize(), input_data_1_tensor->GetAddr(), input_data_1_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));

  OM2_CHK_STATUS(args_table_.CopyArgsToDevice());
  OM2_CHK_STATUS(aclmdlRIExecuteAsync(model_handle_, exe_stream));
  auto dev_output0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto output_data_0_tensor = reinterpret_cast<gert::Tensor *>(output_data[0]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(output_data_0_tensor->GetAddr(), output_data_0_tensor->GetSize(), dev_output0_ptr, output_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));

  return ACL_SUCCESS;
}

aclError Om2Model::Run(
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
  auto dev_input0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_0_tensor = reinterpret_cast<gert::Tensor *>(input_data[0]);
  OM2_CHK_STATUS(aclrtMemcpy(dev_input0_ptr, input_data_0_tensor->GetSize(), input_data_0_tensor->GetAddr(), input_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));
  auto dev_input1_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_1_tensor = reinterpret_cast<gert::Tensor *>(input_data[1]);
  OM2_CHK_STATUS(aclrtMemcpy(dev_input1_ptr, input_data_1_tensor->GetSize(), input_data_1_tensor->GetAddr(), input_data_1_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));

  OM2_CHK_STATUS(args_table_.CopyArgsToDevice());
  OM2_CHK_STATUS(aclmdlRIExecute(model_handle_, -1));
  auto dev_output0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto output_data_0_tensor = reinterpret_cast<gert::Tensor *>(output_data[0]);
  OM2_CHK_STATUS(aclrtMemcpy(output_data_0_tensor->GetAddr(), output_data_0_tensor->GetSize(), dev_output0_ptr, output_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));

  return ACL_SUCCESS;
}

} // namespace om2
aclError Om2ModelCreate(om2::Om2ModelHandle *model_handle, const char **bin_files, const void **bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr, uint64_t *session_id) {
  if (*model_handle != nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto *obj = new om2::Om2Model(bin_files, bin_data, bin_size, bin_num, host_weight_mem_ptr, session_id);
  if (obj == nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto ret = obj->InitResources();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->RegisterKernels();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->Load();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  *model_handle = reinterpret_cast<om2::Om2ModelHandle>(obj);
  return ACL_SUCCESS;
}

aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, aclrtStream stream, int input_count, void **input_data, int output_count, void **output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->RunAsync(stream, input_count, input_data, output_count, output_data);
}

aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, int input_count, void **input_data, int output_count, void **output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->Run(input_count, input_data, output_count, output_data);
}

aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle) {
  delete static_cast<om2::Om2Model*>(*model_handle);
  return ACL_SUCCESS;
})";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ProgramGeneratorUt, GenerateLoadAndRunSourceForAicpu_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);
  context.func_handle_indices["name"] = 0;

  Program program;
  ASSERT_EQ(GenerateLoadAndRunSource(context, program), SUCCESS);

  auto &load_and_run_nodes = program[static_cast<size_t>(GeneratedFileIndex::kLoadingAndRunningFile)];
  ASSERT_FALSE(load_and_run_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(load_and_run_nodes, output);
  const std::string expected = R"((#include "g1_interface.h"

namespace om2 {
namespace {
constexpr const size_t max_launch_cfg_num = 8UL;
constexpr int64_t kDImEndFlag = std::numeric_limits<int64_t>::min();
constexpr uint32_t kAicpuArgsExtInfoAddrOffset = 12U;
constexpr uint32_t kAicpuArgsio_addr_offset = 20U;

aclError UpdateExtInfoSession(uint8_t *extInfo, size_t session_info_offset, uint64_t *session_id, uint64_t *kernel_id) {
  AicpuSessionInfo *session_info = reinterpret_cast<AicpuSessionInfo *>(&(extInfo[session_info_offset]));
  session_info->sessionId = *session_id;
  session_info->kernelId = *kernel_id;
  session_info->sessFlag = true;
  (*kernel_id)++;
  return ACL_SUCCESS;
}
aclError AssembleAicpuExtInfo(uint8_t *ext_info, size_t ext_info_len, int32_t session_info_offset, uint64_t *session_id, uint64_t *kernel_id, std::vector<void *> &dev_ext_info_mem_ptrs, size_t index) {
  std::unique_ptr<uint8_t[]> tmp_ext_info = std::make_unique<uint8_t[]>(ext_info_len);
  memcpy_s(tmp_ext_info.get(), ext_info_len, ext_info, ext_info_len);
  if (session_info_offset != -1) {
    OM2_CHK_STATUS(UpdateExtInfoSession(tmp_ext_info.get(), session_info_offset, session_id, kernel_id));
  }
  void *dev_ptr = nullptr;
  OM2_CHK_STATUS(aclrtMallocAlign32(&(dev_ptr), ext_info_len, ACL_MEM_MALLOC_HUGE_FIRST));
  OM2_CHK_STATUS(aclrtMemcpy(dev_ptr, ext_info_len, tmp_ext_info.get(), ext_info_len, ACL_MEMCPY_HOST_TO_DEVICE));
  dev_ext_info_mem_ptrs[index] = dev_ptr;
  return ACL_SUCCESS;
}
aclError AssembleAicpuArgs(uint8_t *args, size_t args_len, void *ext_info_addr, size_t ext_info_len, std::vector<uint64_t> &io_addr, void *target_args_ptr) {
  std::unique_ptr<uint8_t[]> tmp_args = std::make_unique<uint8_t[]>(args_len);
  memcpy_s(tmp_args.get(), args_len, args, args_len);
  const auto aicpu_param_head = reinterpret_cast<AicpuParamHead*>(tmp_args.get());
  aicpu_param_head->extInfoLength = static_cast<uint32_t>(ext_info_len);
  uint64_t ext_info_addr_value = reinterpret_cast<uint64_t>(ext_info_addr);
  memcpy_s(tmp_args.get() + kAicpuArgsExtInfoAddrOffset, sizeof(uint64_t), &(ext_info_addr_value), sizeof(uint64_t));
  size_t addrs_size = sizeof(uint64_t) * io_addr.size();
  memcpy_s(tmp_args.get() + kAicpuArgsio_addr_offset, addrs_size, io_addr.data(), addrs_size);
  memcpy_s(target_args_ptr, args_len, tmp_args.get(), args_len);
  return ACL_SUCCESS;
}
aclError AicpuKernelTaskDistribute(const std::vector<uint8_t>& args, ArgsInfo *args_info, aclrtFuncHandle func_handle,
                              uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
  OM2_CHK_NOTNULL(args_info);
  OM2_CHK_STATUS(memcpy_s(args_info->host_addr, args_info->size, args.data(), args.size()));
  OM2_CHK_STATUS(
    aclrtLaunchKernelV2(
      func_handle,
      block_dim,
      args_info->dev_addr,
      args_info->size,
      config,
      stream
    )
  );
  return ACL_SUCCESS;
}  

struct LaunchKernelCfgHolder {
  aclrtLaunchKernelCfg cfg{};
  aclrtLaunchKernelAttr attrs[max_launch_cfg_num];
};

struct LaunchKernelConfig {
  uint8_t schedule_mode{0U};
  aclrtEngineType engine_type{ACL_RT_ENGINE_TYPE_AIC};
  uint32_t block_dim_offset{0U};
  bool is_block_task_prefetch{false};
  bool is_data_dump{false};
  uint16_t time_out{0U};
  uint32_t local_memory_size{0U};
};

void AssembleLaunchConfig(LaunchKernelCfgHolder &holder, const LaunchKernelConfig &launch_config) {
  size_t actual_cfg_num = 0UL;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
  holder.attrs[actual_cfg_num].value.schemMode = launch_config.schedule_mode;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
  holder.attrs[actual_cfg_num].value.engineType = launch_config.engine_type;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET;
  holder.attrs[actual_cfg_num].value.blockDimOffset = launch_config.block_dim_offset;
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH;
  holder.attrs[actual_cfg_num].value.isBlockTaskPrefetch =
     static_cast<uint8_t>(launch_config.is_block_task_prefetch);
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP;
  holder.attrs[actual_cfg_num].value.isDataDump = static_cast<uint8_t>(launch_config.is_data_dump);
  actual_cfg_num++;
  holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
  holder.attrs[actual_cfg_num].value.timeout = launch_config.time_out;
  actual_cfg_num++;
  holder.cfg.attrs = &holder.attrs[0];
  holder.cfg.numAttrs = actual_cfg_num;
}

aclError KernelTaskDistribute(const std::vector<uint64_t>& io_addrs, ArgsInfo *args_info, aclrtFuncHandle func_handle,
                              uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
  OM2_CHK_NOTNULL(args_info);
  OM2_CHK_STATUS(memcpy_s(args_info->host_addr, args_info->size, io_addrs.data(), io_addrs.size() * sizeof(uint64_t)));
  OM2_CHK_STATUS(
    aclrtLaunchKernelV2(
      func_handle,
      block_dim,
      args_info->dev_addr,
      args_info->size,
      config,
      stream
    )
  );
  return ACL_SUCCESS;
}
} // namespace
aclError Om2Model::Load() {
  dev_ext_info_mem_ptrs_.resize(0);
  // ============================= add1 ===============================
  auto op2_input0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op2_input1 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op2_output0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  std::vector<uint64_t> op2_iow_addr = FlattenHostArgs(op2_input0, op2_input1, op2_output0);
  const char* op2_args_str = "";
  const char* op2_ext_info_str = "";
  std::vector<uint8_t> op2_args(84);
  AssembleAicpuExtInfo(reinterpret_cast<uint8_t*>(const_cast<char*>(op2_ext_info_str)), , -1, session_id_, &kernel_id_, dev_ext_info_mem_ptrs_, 0");
  AssembleAicpuArgs(reinterpret_cast<uint8_t*>(const_cast<char*>(op2_args_str)), , dev_ext_info_mem_ptrs_[0], , op2_iow_addr, op2_args.data());
  LaunchKernelCfgHolder op2_cfg_holder;
  AssembleLaunchConfig(op2_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
  OM2_CHK_STATUS((KernelTaskDistribute(op2_args, args_table_.GetArgsInfo(0), func_handles_[0], 8, stream_list_[0], &op2_cfg_holder.cfg)));

  // ============================= add2 ===============================
  auto op4_input0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op4_input1 = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto op4_output0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  std::vector<uint64_t> op4_iow_addr = FlattenHostArgs(op4_input0, op4_input1, op4_output0);
  const char* op4_args_str = "";
  const char* op4_ext_info_str = "";
  std::vector<uint8_t> op4_args(84);
  AssembleAicpuExtInfo(reinterpret_cast<uint8_t*>(const_cast<char*>(op4_ext_info_str)), , -1, session_id_, &kernel_id_, dev_ext_info_mem_ptrs_, 1");
  AssembleAicpuArgs(reinterpret_cast<uint8_t*>(const_cast<char*>(op4_args_str)), , dev_ext_info_mem_ptrs_[1], , op4_iow_addr, op4_args.data());
  LaunchKernelCfgHolder op4_cfg_holder;
  AssembleLaunchConfig(op4_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
  OM2_CHK_STATUS((KernelTaskDistribute(op4_args, args_table_.GetArgsInfo(1), func_handles_[0], 8, stream_list_[0], &op4_cfg_holder.cfg)));


  OM2_CHK_STATUS(aclmdlRIBuildEnd(model_handle_, nullptr));
  return ACL_SUCCESS;
}

aclError Om2Model::RunAsync(
  aclrtStream &exe_stream,
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
  auto dev_input0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_0_tensor = reinterpret_cast<gert::Tensor *>(input_data[0]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(dev_input0_ptr, input_data_0_tensor->GetSize(), input_data_0_tensor->GetAddr(), input_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));
  auto dev_input1_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_1_tensor = reinterpret_cast<gert::Tensor *>(input_data[1]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(dev_input1_ptr, input_data_1_tensor->GetSize(), input_data_1_tensor->GetAddr(), input_data_1_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));

  OM2_CHK_STATUS(args_table_.CopyArgsToDevice());
  OM2_CHK_STATUS(aclmdlRIExecuteAsync(model_handle_, exe_stream));
  auto dev_output0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto output_data_0_tensor = reinterpret_cast<gert::Tensor *>(output_data[0]);
  OM2_CHK_STATUS(aclrtMemcpyAsync(output_data_0_tensor->GetAddr(), output_data_0_tensor->GetSize(), dev_output0_ptr, output_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE, exe_stream));

  return ACL_SUCCESS;
}

aclError Om2Model::Run(
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
  auto dev_input0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_0_tensor = reinterpret_cast<gert::Tensor *>(input_data[0]);
  OM2_CHK_STATUS(aclrtMemcpy(dev_input0_ptr, input_data_0_tensor->GetSize(), input_data_0_tensor->GetAddr(), input_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));
  auto dev_input1_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto input_data_1_tensor = reinterpret_cast<gert::Tensor *>(input_data[1]);
  OM2_CHK_STATUS(aclrtMemcpy(dev_input1_ptr, input_data_1_tensor->GetSize(), input_data_1_tensor->GetAddr(), input_data_1_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));

  OM2_CHK_STATUS(args_table_.CopyArgsToDevice());
  OM2_CHK_STATUS(aclmdlRIExecute(model_handle_, -1));
  auto dev_output0_ptr = GET_ADDR(total_dev_mem_ptr_, 1024);
  auto output_data_0_tensor = reinterpret_cast<gert::Tensor *>(output_data[0]);
  OM2_CHK_STATUS(aclrtMemcpy(output_data_0_tensor->GetAddr(), output_data_0_tensor->GetSize(), dev_output0_ptr, output_data_0_tensor->GetSize(), ACL_MEMCPY_DEVICE_TO_DEVICE));

  return ACL_SUCCESS;
}

} // namespace om2
aclError Om2ModelCreate(om2::Om2ModelHandle *model_handle, const char **bin_files, const void **bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr, uint64_t *session_id) {
  if (*model_handle != nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto *obj = new om2::Om2Model(bin_files, bin_data, bin_size, bin_num, host_weight_mem_ptr, session_id);
  if (obj == nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto ret = obj->InitResources();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->RegisterKernels();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->Load();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  *model_handle = reinterpret_cast<om2::Om2ModelHandle>(obj);
  return ACL_SUCCESS;
}

aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, aclrtStream stream, int input_count, void **input_data, int output_count, void **output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->RunAsync(stream, input_count, input_data, output_count, output_data);
}

aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, int input_count, void **input_data, int output_count, void **output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->Run(input_count, input_data, output_count, output_data);
}

aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle) {
  delete static_cast<om2::Om2Model*>(*model_handle);
  return ACL_SUCCESS;
})";
  ASSERT_EQ(output.str(), expected + "\n");
}

} // namespace ge
