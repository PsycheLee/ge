/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <fstream>
#include <regex>
#include <sys/stat.h>
#include "om2_codegen.h"
#include "task_code_generator/task_code_generator_factory.h"
#include "task_code_generator/task_code_generator.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "graph/utils/op_type_utils.h"
#include "mmpa/mmpa_api.h"

namespace ge {
namespace {
const std::regex kSafePathRegex(R"(^(?!.*\.{2})[A-Za-z0-9./+\-_]+$)");  // 允许字母、数字、_ / . -, 但禁止..
bool IsSupportedTask(ModelTaskType model_task_type) {
  return model_task_type == ModelTaskType::MODEL_TASK_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_END_GRAPH;
}

Status GenHeader(Om2CodePrinter &code_printer) {
  std::string file_header = R"(#include "acl/acl.h"
#include "acl/acl.h"
#include "acl/acl_base.h"
#include "runtime/base.h"
#include "runtime/kernel.h"
#include "runtime/rt_model.h"
#include "runtime/rts/rts_kernel.h"

#include <unordered_map>
#include <iostream>
#include <cstddef>
#include <vector>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace utor {
using Status = uint32_t;
constexpr int32_t SUCCESS = ACL_SUCCESS;
constexpr int32_t FAILED = ACL_ERROR_FAILURE;

enum LogLevel {
  LOG_LEVEL_DEBUG,
  LOG_LEVEL_INFO,
  LOG_LEVEL_WARN,
  LOG_LEVEL_ERROR,
};

// 设置默认的日志级别
constexpr LogLevel LOG_LEVEL = LOG_LEVEL_DEBUG;

inline std::string currentDateTime() {
  std::time_t now = std::time(nullptr);
  std::tm *tm_now = std::localtime(&now);
  std::ostringstream oss;
  oss << std::put_time(tm_now, "%Y-%m-%d %H:%M:%S");
  return oss.str();
}

inline const char *logLevelToString(LogLevel level) {
  switch (level) {
    case LOG_LEVEL_DEBUG:
      return "DEBUG";
    case LOG_LEVEL_INFO:
      return "INFO";
    case LOG_LEVEL_WARN:
      return "WARN";
    case LOG_LEVEL_ERROR:
      return "ERROR";
    default:
      return "UNKNOWN";
  }
}

template <typename... Args>
std::string formatString(const std::string &format, Args... args) {
  // todo fix compile warning: format not a string literal and no format
  // arguments [-Wformat-security]
  int size_s = std::snprintf(nullptr, 0, format.c_str(), args...) + 1;
  if (size_s <= 0) {
    return "Error during formatting log.";
  }
  auto size = static_cast<size_t>(size_s);
  auto buf = std::unique_ptr<char[]>(new char[size]);
  std::snprintf(buf.get(), size, format.c_str(), args...);
  return std::string(buf.get(), buf.get() + size - 1);
}
}  // namespace utor

#define LOG(level, format, ...)                                                 \
  do {                                                                          \
    if (level >= utor::LOG_LEVEL) {                                             \
      std::ostringstream oss;                                                   \
      oss << "[" << utor::logLevelToString(level) << "] ";                      \
      oss << "[" << utor::currentDateTime() << "] ";                            \
      oss << "[" << __FILE__ << ":" << __LINE__ << ":" << __FUNCTION__ << "] "; \
      oss << utor::formatString(format, ##__VA_ARGS__) << std::endl;            \
      std::cout << oss.str();                                                   \
    }                                                                           \
  } while (0)

#define LOG_DEBUG(format, ...) LOG(utor::LOG_LEVEL_DEBUG, format, ##__VA_ARGS__)
#define LOG_INFO(format, ...) LOG(utor::LOG_LEVEL_INFO, format, ##__VA_ARGS__)
#define LOG_WARN(format, ...) LOG(utor::LOG_LEVEL_WARN, format, ##__VA_ARGS__)
#define LOG_ERROR(error_code, format, ...) \
  LOG(utor::LOG_LEVEL_ERROR, "error_code=%d," format, (error_code), ##__VA_ARGS__)

#define APP_CHK_STATUS(expr, ...)            \
  do {                                       \
    const utor::Status _chk_status = (expr); \
    if (_chk_status != utor::SUCCESS) {      \
      LOG_ERROR(_chk_status, __VA_ARGS__);   \
      return _chk_status;                    \
    }                                        \
  } while (false)

#define APP_CHK_RT_STATUS(expr, ...)       \
  do {                                     \
    const rtError_t _chk_status = (expr);  \
    if (_chk_status != RT_ERROR_NONE) {    \
      LOG_ERROR(_chk_status, __VA_ARGS__); \
      return _chk_status;                  \
    }                                      \
  } while (false)

#define APP_CHK_NOTNULL(ptr, ...)                                         \
  do {                                                                    \
    if ((ptr) == nullptr) {                                               \
      LOG_ERROR(utor::FAILED, "Pointer " #ptr " is NULL, please check."); \
      return utor::FAILED;                                                \
    }                                                                     \
  } while (false)

#define APP_CHK_TRUE(expr, ...)                                         \
  do {                                                                  \
    if (!(expr)) {                                                      \
      LOG_ERROR(utor::FAILED, "Check failed: " #expr ", " __VA_ARGS__); \
      return utor::FAILED;                                              \
    }                                                                   \
  } while (false)

namespace omxutils {
struct BinaryBuffer {
  std::unique_ptr<uint8_t[]> data;
  size_t size = 0;
};

BinaryBuffer ReadBinaryFileToBuffer(const std::string &file_path) {
  BinaryBuffer result;

  std::ifstream file(file_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    std::cerr << "Error: failed to open file: " << file_path << std::endl;
    return result;
  }

  std::streamsize file_size = file.tellg();
  if (file_size <= 0) {
    LOG_ERROR(utor::FAILED, "Error: failed to read file size %zu", file_size);
    return result;
  }

  result.size = static_cast<size_t>(file_size);
  result.data = std::make_unique<uint8_t[]>(result.size);

  file.seekg(0, std::ios::beg);
  file.read(reinterpret_cast<char *>(result.data.get()), result.size);
  if (!file.good()) {
    LOG_ERROR(utor::FAILED, "failed to read file");
    file.close();
    result.data.reset();
    result.size = 0;
  }

  return result;
}

// todo: 晚点改造一个打印到文件的函数
template <typename T>
void PrintTensor(const T *arr, size_t elem_size) {
  if ((arr != nullptr) && (elem_size > 0)) {
    LOG_WARN("Skip printing tensor, arr is %p and elem_size is %zu", arr, elem_size);
    return;
  }

  std::cout << "Tensor elements (" << elem_size << "):" << std::endl;
  for (size_t i = 0; i < elem_size; ++i) {
    std::cout << "  [" << i << "] = " << arr[i] << std::endl;
  }
  std::cout << "--- End of tensor ---" << std::endl;
}

// 支持形状信息（多维张量）
template <typename T>
void PrintTensorRecursive(const T *arr, const std::vector<int64_t> &shape, const size_t dim, const size_t offset) {
  if (dim == shape.size() - 1) {
    std::cout << "[";
    for (size_t i = 0; i < shape[dim]; ++i) {
      std::cout << arr[offset + i];
      if (i + 1 < shape[dim]) std::cout << ", ";
    }
    std::cout << "]";
    return;
  }

  std::cout << "[";
  size_t step = 1;
  for (size_t i = dim + 1; i < shape.size(); ++i) step *= shape[i];

  for (size_t i = 0; i < shape[dim]; ++i) {
    if (i > 0) std::cout << ",\n ";
    PrintTensorRecursive(arr, shape, dim + 1, offset + i * step);
  }
  std::cout << "]";
}

template <typename T>
void PrintTensor(const T *arr, const std::vector<int64_t> &shape) {
  if ((arr == nullptr) || shape.empty()) {
    LOG_WARN("Skip printing tensor, arr is %p or shape is empty", arr);
    return;
  }

  std::cout << "Tensor shape: [";
  for (size_t i = 0; i < shape.size(); ++i) {
    std::cout << shape[i];
    if (i + 1 < shape.size()) std::cout << ", ";
  }
  std::cout << "]\n";

  PrintTensorRecursive(arr, shape, 0, 0);
  std::cout << std::endl;
}
}

namespace {
constexpr const size_t max_launch_cfg_num = 8UL;
typedef void *TensorHandle;
template <size_t N_IN, size_t N_OUT>
struct ArgsPack {
  void *in[N_IN];
  void *out[N_OUT];
};
struct OmxTensor {
  void* tensor_addr;
  size_t size;
};
struct TaskInfo {
  rtFuncHandle func_handle;
  uint32_t block_dim;
  rtLaunchKernelAttr_t attrs_buf[max_launch_cfg_num];
  rtKernelLaunchCfg_t rt_launch_config;
  TaskInfo(rtFuncHandle func_hdl, uint32_t blk_dim) {
    func_handle = func_hdl;
    block_dim = blk_dim;
    rt_launch_config.attrs = attrs_buf;
    rt_launch_config.numAttrs = 0;
  }
};

class ModelArgsTable {
 public:
  void InsertTaskInfo(const char *op_index, TaskInfo &task_info) {
    args_table.emplace(op_index, task_info);
  }
  TaskInfo *GetTaskInfoByIndex(const char *op_index) {
    auto it = args_table.find(op_index);
    if (it == args_table.end()) {
        return nullptr;
    }
    return &it->second;
  }
 private:
  std::unordered_map<std::string, TaskInfo> args_table;
};

utor::Status AicoreRegisterKernel(rtFuncHandle &func_handle, uint32_t magic, const std::string &kernel_name) {
  const std::string kernel_file = "./.tmp_omx_workspace/kernels/" + kernel_name + ".o";
  const auto &kernel_buf = omxutils::ReadBinaryFileToBuffer(kernel_file);
  APP_CHK_TRUE((kernel_buf.size > 0) && (kernel_buf.data != nullptr));

  rtLoadBinaryConfig_t load_options;
  rtLoadBinaryOption_t option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.optionId = RT_LOAD_BINARY_OPT_MAGIC;
  option.value.magic = magic;
  rtBinHandle bin_handle;
  APP_CHK_RT_STATUS(rtsBinaryLoadFromData(kernel_buf.data.get(), kernel_buf.size, &load_options, &bin_handle));
  APP_CHK_RT_STATUS(
      rtsFuncGetByName(bin_handle, kernel_name.c_str(), &func_handle));
  return utor::SUCCESS;
})";
  code_printer.AddLine(file_header);
  code_printer.AppendTaskCodeLine(TaskCodeSectionIndex::kDistributionImpl);
  code_printer.AddLine("}  // namespace");
  return SUCCESS;
}

Status GenTaskCode(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  const ComputeGraphPtr compute_graph = ge_model->GetGraph();
  std::unordered_map<int64_t, OpDescPtr> op_list;
  for (const auto node : compute_graph->GetAllNodesPtr()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    op_list[op_desc->GetId()] = op_desc;
  }
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  std::vector<TaskCodeGeneratorPtr> task_code_generator_list;
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  task_code_generator_list.resize(task_size);
  std::unordered_map<std::string, std::string> func_handle_var_names;
  std::unordered_map<int64_t, std::string> offset_to_varname;
  std::unordered_set<ModelTaskType> model_task_types;
  for (size_t i = 0UL; i < task_size; ++i) {
    domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
    auto task_type = static_cast<ModelTaskType>(task_def->type());
    // TODO: 适配所有task类型后去除
    if (!IsSupportedTask(task_type)) {
      continue;
    }
    auto &task_code_generator = task_code_generator_list.at(i);
    task_code_generator = TaskCodeGeneratorFactory::Instance().Create(task_type);
    GE_ASSERT_NOTNULL(task_code_generator, "Failed to create task code generator from type %d, task index %zu",
                      task_def->type(), i);
    const auto op_index = task_code_generator->ParseOpIndex(*task_def);
    if (model_task_types.find(task_type) == model_task_types.end()) {
      GE_ASSERT_SUCCESS(task_code_generator->GenDistributionImplCode(code_printer));
      model_task_types.insert(task_type);
    }
    if (op_index == kInvalidOpIndex) {
      GE_ASSERT_SUCCESS(task_code_generator->GenTaskDistributionCode(code_printer, nullptr, offset_to_varname));
    } else {
      const OpDescPtr op_desc = op_list.at(op_index);
      GE_ASSERT_SUCCESS(
          task_code_generator->GenBinRegisterCode(code_printer, op_desc, *task_def, func_handle_var_names));
      GE_ASSERT_SUCCESS(
          task_code_generator->GenArgsPreparationCode(code_printer, op_desc, *task_def, func_handle_var_names));
      GE_ASSERT_SUCCESS(task_code_generator->GenTaskDistributionCode(code_printer, op_desc, offset_to_varname));
    }
  }
  return SUCCESS;
}

void GenInitResources(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  auto model_task_def = ge_model->GetModelTaskDefPtr();
  code_printer.AddLine(R"(
  utor::Status InitResources() {
    // 1. acl 初始化
    APP_CHK_STATUS(aclInit(nullptr));
    APP_CHK_STATUS(aclrtSetDevice(device_id_));
    // 2. 创建model
    APP_CHK_RT_STATUS(rtModelCreate(&model_handle_, 0));
    APP_CHK_STATUS(aclrtCreateStream(&sink_stream_));
    // 3. 绑定模型流
    APP_CHK_RT_STATUS(rtModelBindStream(model_handle_, sink_stream_, 0)); // 0是首流
    // 4. 申请内存)");
  code_printer.AddLine("    APP_CHK_STATUS(aclrtMallocAlign32(&total_dev_mem_ptr_, " +
                       std::to_string(model_task_def->memory_size()) + ", ACL_MEM_MALLOC_HUGE_FIRST));");
  code_printer.AddLine("    // 5. 加载注册 kernels");
  code_printer.AppendTaskCodeLine(TaskCodeSectionIndex::kBinRegister);
  code_printer.AddLine("    // 5. 准备taskInfo");
  code_printer.AppendTaskCodeLine(TaskCodeSectionIndex::kArgsPreparation);
  code_printer.AddLine(R"(
    return utor::SUCCESS;
  })");
}

void GenOmxModelContainerLoad(Om2CodePrinter &code_printer) {
  code_printer.AddLine(R"(
  utor::Status Load() {
    auto dev_mem_base = reinterpret_cast<uintptr_t>(total_dev_mem_ptr_);)");
  code_printer.AppendTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution);
  code_printer.AddLine(R"(
    APP_CHK_RT_STATUS(rtModelLoadComplete(model_handle_));
    return utor::SUCCESS;
  })");
}

Status GenOmxModelContainerExecute(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  (void)ge_model;
  // TODO: 后续替换成开出来的资源管理类的接口，要做内存复用
  code_printer.AddLine(R"(
  utor::Status MemcpyTensorData(OmxTensor &input0, OmxTensor &input1, OmxTensor &input2, OmxTensor &input3) {
    auto dev_mem_base = reinterpret_cast<uintptr_t>(total_dev_mem_ptr_);
    auto dev_input0_ptr = reinterpret_cast<void *>(dev_mem_base + 2560);
    APP_CHK_STATUS(
        aclrtMemcpy(dev_input0_ptr, input0.size, input0.tensor_addr, input0.size, ACL_MEMCPY_DEVICE_TO_DEVICE));
    auto dev_input1_ptr = reinterpret_cast<void *>(dev_mem_base + 3072);
    APP_CHK_STATUS(
        aclrtMemcpy(dev_input1_ptr, input1.size, input1.tensor_addr, input1.size, ACL_MEMCPY_DEVICE_TO_DEVICE));
    auto dev_input2_ptr = reinterpret_cast<void *>(dev_mem_base + 3584);
    APP_CHK_STATUS(
        aclrtMemcpy(dev_input2_ptr, input2.size, input2.tensor_addr, input2.size, ACL_MEMCPY_DEVICE_TO_DEVICE));
    auto dev_input3_ptr = reinterpret_cast<void *>(dev_mem_base + 2048);
    APP_CHK_STATUS(
        aclrtMemcpy(dev_input3_ptr, input3.size, input3.tensor_addr, input3.size, ACL_MEMCPY_DEVICE_TO_DEVICE));
    return utor::SUCCESS;
  }

  utor::Status Execute(aclrtStream &exe_stream, OmxTensor &input0, OmxTensor &input1, OmxTensor &input2, OmxTensor &input3) {
    // 1. 拷贝输入Tensor
    APP_CHK_STATUS(MemcpyTensorData(input0, input1, input2, input3));

    // 2. model执行
    APP_CHK_RT_STATUS(rtModelExecute(model_handle_, exe_stream, 0));
    APP_CHK_STATUS(aclrtSynchronizeStream(exe_stream));

    return utor::SUCCESS;
  }
)");
  return SUCCESS;
}

Status GenOmxModelContainer(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  code_printer.AddLine(R"(
class OmxModelContainer {
 public:
  OmxModelContainer()
  : device_id_(0),
    model_handle_(nullptr),
    sink_stream_(nullptr) {})");
  GenInitResources(ge_model, code_printer);
  GenOmxModelContainerLoad(code_printer);
  GenOmxModelContainerExecute(ge_model, code_printer);
  code_printer.AddLine(R"(
  utor::Status ReleaseResources() {
    APP_CHK_RT_STATUS(rtModelUnbindStream(model_handle_, sink_stream_));
    APP_CHK_RT_STATUS(rtModelDestroy(model_handle_));
    APP_CHK_STATUS(aclrtDestroyStream(sink_stream_));
    APP_CHK_STATUS(aclrtFree(total_dev_mem_ptr_));
    APP_CHK_STATUS(aclrtResetDevice(device_id_));
    APP_CHK_STATUS(aclFinalize());
    return utor::SUCCESS;
  }
 private:
  int32_t device_id_;
  ModelArgsTable args_table_;
  rtModel_t model_handle_;
  aclrtStream sink_stream_;
  void *total_dev_mem_ptr_;
};)");
  return SUCCESS;
}

Status GenCTypeApi(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  code_printer.AddLine(R"(
extern "C" {
void* omx_create() {
  return new OmxModelContainer();
}

int omx_init_resources(void* h) {
  return static_cast<OmxModelContainer*>(h)->InitResources();
}

int omx_load(void* h) {
  return static_cast<OmxModelContainer*>(h)->Load();
}
)");
  std::stringstream func_signature;
  func_signature << "int omx_exec(void* h, aclrtStream stream";
  std::stringstream func_impl;
  func_impl << "  return static_cast<OmxModelContainer*>(h)->Execute(stream";
  // TODO: 看一下模型输入是否这样是合理的
  size_t input_size = 0U;
  for (const auto &node : compute_graph->GetAllNodes()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (OpTypeUtils::IsDataNode(op_desc->GetType())) {
      input_size++;
    }
  }
  for (size_t i = 0U; i < input_size; i++) {
    func_signature << ", OmxTensor input" << i;
    func_impl << ", input" << i;
  }
  func_signature << ") {" << std::endl;
  func_impl << ");" << std::endl;
  code_printer.AddLine(func_signature.str());
  code_printer.AddLine(func_impl.str());
  code_printer.AddLine(R"(}

int omx_release(void* h) {
  return static_cast<OmxModelContainer*>(h)->ReleaseResources();
}

void omx_destroy(void* h) {
  delete static_cast<OmxModelContainer*>(h);
}
})");
  return SUCCESS;
}

Status GenOmxCpp(const ge::GeModelPtr &ge_model, Om2CodePrinter &code_printer) {
  GE_ASSERT_SUCCESS(GenTaskCode(ge_model, code_printer));
  GenHeader(code_printer);
  GE_ASSERT_SUCCESS(GenOmxModelContainer(ge_model, code_printer));
  GE_ASSERT_SUCCESS(GenCTypeApi(ge_model, code_printer));
  return SUCCESS;
}

Status GetAscendHomePath(std::string &home_path) {
  GELOGI("Enter get opp path schedule");
  const char_t *path_env = nullptr;
  MM_SYS_GET_ENV(MM_ENV_ASCEND_HOME_PATH, path_env);
  GE_ASSERT_TRUE(path_env != nullptr, "[Call][MM_SYS_GET_ENV] Failed to get env ASCEND_OPP_PATH.");
  home_path = path_env;
  std::string file_path = RealPath(home_path.c_str());
  GE_ASSERT_TRUE(!file_path.empty(), "[Call][RealPath] File path %s is invalid.", home_path.c_str());
  if (home_path.back() != '/') {
    home_path += '/';
  }
  GELOGI("Get opp path from env: %s", home_path.c_str());
  return SUCCESS;
}

bool CheckPathInCmdIsValid(const std::string &so_path, const std::string &file_path,
                           const std::string &ascend_include_path) {
  return std::regex_match(so_path, kSafePathRegex) && std::regex_match(file_path, kSafePathRegex) &&
         std::regex_match(ascend_include_path, kSafePathRegex);
}

Status CompileGeneratedCppToSo(const std::string &cpp_file_path, const std::string &so_output_path,
                               bool is_release = true) {
  struct stat st{};
  GE_ASSERT_TRUE(stat(cpp_file_path.c_str(), &st) == 0, "cpp file does not exist: %s", cpp_file_path.c_str());
  std::string ascend_install_path;
  GE_ASSERT_SUCCESS(GetAscendHomePath(ascend_install_path), "Failed to get Ascend install path");
  std::string inc_path = ascend_install_path + "include";
  std::string lib_path =
      is_release ? (ascend_install_path + "runtime/lib64") : (ascend_install_path + "runtime/lib64/stub");
  std::string command =
      "g++ -std=c++17 -O2 -fPIC -shared "
      "-I " +
      inc_path + " -I " + inc_path +
      "/experiment"
      " -I " +
      inc_path +
      "/experiment/runtime"
      " -I " +
      inc_path +
      "/experiment/runtime/runtime"
      " -I " +
      inc_path +
      "/experiment/msprof"
      " -L " +
      lib_path +
      " -lascendcl -lruntime"
      " -x c++ " +
      cpp_file_path + " -o " + so_output_path;
  GELOGI("Compile generated cpp to so, command: %s", command.c_str());
  GE_ASSERT_TRUE(CheckPathInCmdIsValid(so_output_path, cpp_file_path, inc_path), "CheckPathInCmdIsValid failed");
  GE_TIMESTAMP_START(CompileGeneratedCpp);
  GE_ASSERT_TRUE(system(command.c_str()) == 0, "Failed to compile so: %s", so_output_path.c_str());
  GE_TIMESTAMP_END(CompileGeneratedCpp, "CompileGeneratedCpp");
  return GRAPH_SUCCESS;
}
}  // namespace

Status Om2Codegen::Om2CodegenAndCompile(const ge::GeModelPtr &ge_model, vector<std::string> &output_file_paths) const {
  Om2CodePrinter code_printer;
  GE_ASSERT_SUCCESS(GenOmxCpp(ge_model, code_printer));
  auto file_content = code_printer.GetOutputStr();
  std::string cpp_file_path = "./.tmp_omx_workspace/" + ge_model->GetName() + "_om2.cpp";
  std::ofstream omx_cpp_file(cpp_file_path);
  omx_cpp_file << file_content << std::endl;
  omx_cpp_file.close();
  std::string so_file_path = "./.tmp_omx_workspace/lib" + ge_model->GetName() + "_om2.so";
  GE_ASSERT_SUCCESS(
      CompileGeneratedCppToSo(cpp_file_path, so_file_path));
  output_file_paths.insert(output_file_paths.end(), {cpp_file_path, so_file_path});
  return SUCCESS;
}
}  // namespace ge
