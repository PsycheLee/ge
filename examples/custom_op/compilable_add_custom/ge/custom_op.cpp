/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"
// 使用aclrtc接口需要包含的头文件
#include "acl/acl_rt_compile.h"


#include <cmath>

using namespace ge;
#define CHECK_ACL(x)                                                                  \
  do {                                                                                \
    aclError __ret = x;                                                               \
    if (__ret != ACL_ERROR_NONE) {                                                    \
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
      return GRAPH_FAILED;                                                            \
    }                                                                                 \
  } while (0);

namespace {
constexpr const char *kKernelSourceFileName = "add_custom_kernel.asc";
constexpr const char *kCompileOptionDeviceId = "ge.exec.deviceId";
constexpr const char *kCompileOptionJitCompile = "ge.jit_compile";
constexpr const char *kPlatformInfoVersionGroup = "version";
constexpr const char *kPlatformInfoNpuArch = "NpuArch";
constexpr const char *kRtcNpuArchPrefix = "dav-";

bool GetNpuArch(fe::PlatFormInfos &platform_infos, std::string &npu_arch) {
  if (!platform_infos.GetPlatformResWithLock(kPlatformInfoVersionGroup, kPlatformInfoNpuArch, npu_arch)) {
    npu_arch.clear();
    return false;
  }
  return !npu_arch.empty();
}

std::string NormalizeRtcNpuArch(const std::string &npu_arch) {
  if (npu_arch.rfind(kRtcNpuArchPrefix, 0U) == 0U) {
    return npu_arch;
  }
  return std::string(kRtcNpuArchPrefix) + npu_arch;
}

graphStatus BuildRtcCompileOptionFromContext(gert::OpCompileContext *ctx, std::string &rtc_compile_option) {
  if (ctx == nullptr) {
    std::cerr << __FILE__ << ":" << __LINE__ << " Compile context is null, can not build rtc compile option"
              << std::endl;
    return GRAPH_FAILED;
  }
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos optional_infos;
  const auto ret = ctx->GetPlatformInfos(platform_infos, optional_infos);
  if (ret != GRAPH_SUCCESS) {
    std::cerr << __FILE__ << ":" << __LINE__ << " GetPlatformInfos failed, ret: " << ret << std::endl;
    return ret;
  }
  std::string npu_arch;
  if (!GetNpuArch(platform_infos, npu_arch)) {
    std::cerr << __FILE__ << ":" << __LINE__
              << " failed to get NpuArch from platform infos, optional soc_version: "
              << optional_infos.GetSocVersion() << std::endl;
    return GRAPH_FAILED;
  }
  rtc_compile_option = std::string("--npu-arch=") + NormalizeRtcNpuArch(npu_arch);
  std::cout << __FILE__ << ":" << __LINE__ << " build rtc compile option from " << kPlatformInfoNpuArch
            << ", optional soc_version: " << optional_infos.GetSocVersion()
            << ", option: " << rtc_compile_option << std::endl;
  return GRAPH_SUCCESS;
}

void DumpCompileTimeTensorDesc(const char *tag, size_t index, const gert::CompileTimeTensorDesc *td) {
  if (td == nullptr) {
    std::cout << __FILE__ << ":" << __LINE__ << " " << tag << "[" << index << "] tensor desc is null" << std::endl;
    return;
  }
  std::cout << __FILE__ << ":" << __LINE__ << " " << tag << "[" << index << "]"
            << " exist: " << td->IsExist()
            << ", data_type: " << td->GetDataType()
            << ", storage_format: " << td->GetStorageFormat()
            << ", origin_format: " << td->GetOriginFormat() << std::endl;
}

void DumpComputeNodeInfo(gert::OpCompileContext *ctx) {
  if (ctx == nullptr) {
    std::cout << __FILE__ << ":" << __LINE__ << " skip GetComputeNodeInfo because ctx is null" << std::endl;
    return;
  }
  const auto *const compute_node_info = ctx->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    std::cout << __FILE__ << ":" << __LINE__ << " compute_node_info is null" << std::endl;
    return;
  }

  const auto inputs_num = compute_node_info->GetInputsNum();
  const auto outputs_num = compute_node_info->GetOutputsNum();
  std::cout << __FILE__ << ":" << __LINE__ << " compute_node_info node_name: "
            << ((compute_node_info->GetNodeName() == nullptr) ? "<null>" : compute_node_info->GetNodeName())
            << ", node_type: "
            << ((compute_node_info->GetNodeType() == nullptr) ? "<null>" : compute_node_info->GetNodeType())
            << ", ir_inputs_num: " << compute_node_info->GetIrInputsNum()
            << ", inputs_num: " << inputs_num
            << ", outputs_num: " << outputs_num << std::endl;

  for (size_t i = 0; i < inputs_num; ++i) {
    DumpCompileTimeTensorDesc("input", i, compute_node_info->GetInputTdInfo(i));
  }
  for (size_t i = 0; i < outputs_num; ++i) {
    DumpCompileTimeTensorDesc("output", i, compute_node_info->GetOutputTdInfo(i));
  }
}

void DumpCompileOption(gert::OpCompileContext *ctx, const char *option_key) {
  if ((ctx == nullptr) || (option_key == nullptr)) {
    std::cout << __FILE__ << ":" << __LINE__ << " skip GetOption because ctx or option_key is null" << std::endl;
    return;
  }
  AscendString option_key_str(option_key);
  AscendString option_value;
  const auto ret = ctx->GetOption(option_key_str, option_value);
  if (ret != GRAPH_SUCCESS) {
    std::cout << __FILE__ << ":" << __LINE__ << " ctx->GetOption(" << option_key << ") ret: " << ret << std::endl;
    return;
  }
  const auto *const value_str = option_value.GetString();
  std::cout << __FILE__ << ":" << __LINE__ << " ctx->GetOption(" << option_key << ") ret: " << ret
            << ", value: " << ((value_str == nullptr) ? "<null>" : value_str) << std::endl;
}

void DumpPlatformInfos(gert::OpCompileContext *ctx) {
  if (ctx == nullptr) {
    std::cout << __FILE__ << ":" << __LINE__ << " skip GetPlatformInfos because ctx is null" << std::endl;
    return;
  }
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos optional_infos;
  const auto ret = ctx->GetPlatformInfos(platform_infos, optional_infos);
  std::cout << __FILE__ << ":" << __LINE__ << " ctx->GetPlatformInfos ret: " << ret << std::endl;
  if (ret != GRAPH_SUCCESS) {
    return;
  }

  const auto core_num = platform_infos.GetCoreNum();
  std::string npu_arch;
  const bool got_npu_arch = GetNpuArch(platform_infos, npu_arch);
  std::cout << __FILE__ << ":" << __LINE__ << " platform_infos core_num: " << core_num
            << ", got_npu_arch: " << got_npu_arch
            << ", npu_arch_key: " << kPlatformInfoNpuArch
            << ", npu_arch: " << (got_npu_arch ? npu_arch : "<unavailable>")
            << std::endl;

  std::cout << __FILE__ << ":" << __LINE__ << " optional_infos soc_version: " << optional_infos.GetSocVersion()
            << ", ai_core_num: " << optional_infos.GetAICoreNum() << std::endl;
}

void DumpShape(const char *tag, const ge::Shape &shape) {
  std::cout << __FILE__ << ":" << __LINE__ << " " << tag << " dim_num: " << shape.GetDimNum() << ", dims: [";
  const auto dims = shape.GetDims();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i != 0U) {
      std::cout << ", ";
    }
    std::cout << dims[i];
  }
  std::cout << "]" << std::endl;
}

void DumpCompileInputShape(gert::OpCompileContext *ctx, size_t ir_input) {
  if (ctx == nullptr) {
    std::cout << __FILE__ << ":" << __LINE__ << " skip GetShape because ctx is null" << std::endl;
    return;
  }
  const auto shape = ctx->GetShape(ir_input);
  const std::string tag = std::string("ctx->GetShape(") + std::to_string(ir_input) + ")";
  DumpShape(tag.c_str(), shape);
}

std::string LoadTextFromFile(const std::string &filePath) {
  std::ifstream file(filePath, std::ios::in);
  if (!file) {
    return {};
  }

  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

std::string GetCurrentLibraryDir() {
  Dl_info info {};
  if ((dladdr(reinterpret_cast<void *>(&GetCurrentLibraryDir), &info) == 0) || (info.dli_fname == nullptr)) {
    return {};
  }
  const std::string library_path = info.dli_fname;
  const auto pos = library_path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0) {
    return "/";
  }
  return library_path.substr(0, pos);
}

std::string GetKernelSourcePath() {
  const auto library_dir = GetCurrentLibraryDir();
  if (library_dir.empty()) {
    return {};
  }
  if (library_dir == "/") {
    return library_dir + kKernelSourceFileName;
  }
  return library_dir + "/" + kKernelSourceFileName;
}
}  // namespace

class AddCustom : public EagerExecuteOp, public CompilableOp, public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Execute started, deviceELF_ size: " << deviceELF_.size() << std::endl;
    if (deviceELF_.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " deviceELF_ is empty " << std::endl;
      return GRAPH_FAILED;
    }
    // 从二进制数据中获取 Kernel 句柄
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption binary_load_option;
    aclrtBinaryLoadOptions binary_load_options;

    binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;

    binary_load_options.numOpt = 1;
    binary_load_options.options = &binary_load_option;

    CHECK_ACL(aclrtBinaryLoadFromData(deviceELF_.data(), deviceELF_.size(), &binary_load_options, &bin_handle));
    std::cout << __FILE__ << ":" << __LINE__ << " binary loaded successfully, size: " << deviceELF_.size() << std::endl;

    CHECK_ACL(aclrtBinaryGetFunction(bin_handle, "add_custom", &func_handle));
    std::cout << __FILE__ << ":" << __LINE__ << " function add_custom obtained successfully" << std::endl;

    // 获取算子输入 Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    std::cout << __FILE__ << ":" << __LINE__ << " input tensors obtained, input_x addr: " << input_x->GetAddr()
              << ", input_y addr: " << input_y->GetAddr() << std::endl;

    // 申请输出内存
    const gert::StorageShape &output_shape = input_x->GetShape();

    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);

    // 拼装 args
    struct __attribute__((packed)) {
      const void *arg0 __attribute__((aligned(8)));
      const void *arg1 __attribute__((aligned(8)));
      void *arg2 __attribute__((aligned(8)));
    } args = {
      input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr()
    };

    // 获取需处理的元素个数和 grid
    const int64_t n_elements = input_x->GetShapeSize();
    // 核函数实现中指定的一次性处理的数据块大小
    const int32_t BLOCK_SIZE_VALUE = 1024;
    // 向量加法按照1维网格的方式分块处理，因此需要计算grid_x的值，grid_y/grid_z默认为1
    const int32_t grid_x = std::ceil(static_cast<double>(n_elements) / (BLOCK_SIZE_VALUE));
    const int32_t grid_y = 1;
    const int32_t grid_z = 1;
    const int32_t block_num = grid_x * grid_y * grid_z;

    // 获取 stream
    void *stream = ctx->GetStream();

    CHECK_ACL(aclrtLaunchKernelWithHostArgs(func_handle, static_cast<uint32_t>(block_num), stream, nullptr,
                                            static_cast<void *>(&args), sizeof(args), nullptr, 0));
    std::cout << __FILE__ << ":" << __LINE__ << " kernel launched successfully with block_num: " << block_num
              << std::endl;
    CHECK_ACL(aclrtBinaryUnLoad(bin_handle));
    std::cout << __FILE__ << ":" << __LINE__ << " binary unloaded successfully" << std::endl;
    return GRAPH_SUCCESS;
  }
  graphStatus Compile(gert::OpCompileContext *ctx) override {
    if (ctx == nullptr) {
      std::cerr << __FILE__ << ":" << __LINE__ << " Compile context is null" << std::endl;
      return GRAPH_FAILED;
    }
    DumpCompileOption(ctx, kCompileOptionDeviceId);
    DumpCompileOption(ctx, kCompileOptionJitCompile);
    DumpComputeNodeInfo(ctx);
    DumpPlatformInfos(ctx);
    DumpCompileInputShape(ctx, 0);
    DumpCompileInputShape(ctx, 1);
    const auto source_path = GetKernelSourcePath();
    const auto source = LoadTextFromFile(source_path);
    if (source.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to load kernel source from: " << source_path << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " Compile started" << std::endl;
    std::string rtc_compile_option;
    const auto build_option_ret = BuildRtcCompileOptionFromContext(ctx, rtc_compile_option);
    if (build_option_ret != GRAPH_SUCCESS) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to build rtc compile option, ret: "
                << build_option_ret << std::endl;
      return build_option_ret;
    }
    aclrtcProg prog;
    CHECK_ACL(aclrtcCreateProg(&prog, source.c_str(), "add_custom", 0, nullptr, nullptr));
    std::cout << __FILE__ << ":" << __LINE__ << " aclrtcCreateProg succeeded" << std::endl;

    // aclrtc流程，结合 OpCompileContext 中的平台信息组装毕昇编译器选项，再调用aclrtcCompileProg进行编译
    const char *options[] = {
        rtc_compile_option.c_str(),
    };
    const int numOptions = sizeof(options) / sizeof(options[0]);
    CHECK_ACL(aclrtcCompileProg(prog, numOptions, options));
    std::cout << __FILE__ << ":" << __LINE__ << " aclrtcCompileProg succeeded" << std::endl;

    // aclrtc流程，获取Device侧二进制内容和大小
    size_t binDataSizeRet;
    CHECK_ACL(aclrtcGetBinDataSize(prog, &binDataSizeRet));
    std::cout << __FILE__ << ":" << __LINE__ << " binary data size: " << binDataSizeRet << std::endl;
    std::vector<uint8_t> deviceELF(binDataSizeRet);
    CHECK_ACL(aclrtcGetBinData(prog, reinterpret_cast<char *>(deviceELF.data())));
    deviceELF_ = std::move(deviceELF);
    std::cout << __FILE__ << ":" << __LINE__ << " deviceELF_ size: " << deviceELF_.size() << std::endl;
    aclrtcDestroyProg(&prog);
    std::cout << __FILE__ << ":" << __LINE__ << " Compile completed successfully" << std::endl;
    return GRAPH_SUCCESS;
  };

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize started, deviceELF_ size: " << deviceELF_.size()
              << std::endl;
    buffer = std::move(deviceELF_);
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize completed, buffer size: " << buffer.size() << std::endl;
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize started, buffer size: " << buffer.size() << std::endl;
    deviceELF_ = std::move(buffer);
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize completed, deviceELF_ size: " << deviceELF_.size()
              << std::endl;
    return GRAPH_SUCCESS;
  }

 private:
  std::vector<uint8_t> deviceELF_;
};

REG_AUTO_MAPPING_OP(AddCustom);
