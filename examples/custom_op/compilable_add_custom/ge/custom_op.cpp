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
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <sstream>
#include <string>
#include "graph/custom_op.h"
#include "graph/op_desc.h"
#include "acl/acl_rt.h"
// 使用aclrtc接口需要包含的头文件
#include "acl/acl_rt_compile.h"


#include <cmath>

using namespace ge;
using KernelBinary = std::vector<uint8_t>;
using KernelBinaryMap = std::map<std::string, KernelBinary>;

namespace kernel_binary_map_utils {
graphStatus Serialize(const KernelBinaryMap &kernel_binary_map, std::vector<uint8_t> &buffer);
graphStatus Deserialize(const std::vector<uint8_t> &buffer, KernelBinaryMap &kernel_binary_map);
}  // namespace kernel_binary_map_utils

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

void AppendBinaryKeyPart(std::ostringstream &builder,
                         const char *tensor_name,
                         const ge::DataType data_type,
                         const ge::Format origin_format,
                         const ge::Format storage_format) {
  builder << tensor_name
          << "{dt=" << static_cast<int32_t>(data_type)
          << ",of=" << static_cast<int32_t>(origin_format)
          << ",sf=" << static_cast<int32_t>(storage_format);
}

template <typename ShapeT>
void AppendShapeKey(std::ostringstream &builder, const char *shape_name, const ShapeT &shape) {
  builder << "," << shape_name << "=[";
  for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
    if (i != 0U) {
      builder << ",";
    }
    builder << shape.GetDim(i);
  }
  builder << "]";
}

template <typename OriginShapeT, typename StorageShapeT>
void AppendBinaryKeyPartWithShape(std::ostringstream &builder,
                                  const char *tensor_name,
                                  const ge::DataType data_type,
                                  const ge::Format origin_format,
                                  const ge::Format storage_format,
                                  const OriginShapeT &origin_shape,
                                  const StorageShapeT &storage_shape) {
  AppendBinaryKeyPart(builder, tensor_name, data_type, origin_format, storage_format);
  AppendShapeKey(builder, "origin_shape", origin_shape);
  AppendShapeKey(builder, "storage_shape", storage_shape);
  builder << "}";
}

std::string BuildCompileBinaryKey(gert::OpCompileContext *ctx) {
  if (ctx == nullptr) {
    std::cerr << __FILE__ << ":" << __LINE__ << " compile context is null when building compile key" << std::endl;
    return {};
  }
  auto *const op_desc = ctx->GetInputValue<ge::OpDesc *>(0);
  if (op_desc == nullptr) {
    std::cerr << __FILE__ << ":" << __LINE__ << " op_desc is null when building compile key" << std::endl;
    return {};
  }
  const auto input_x_desc = op_desc->GetInputDesc(0);
  const auto input_y_desc = op_desc->GetInputDesc(1);
  const auto output_z_desc = op_desc->GetOutputDesc(0);
  if ((input_x_desc.IsValid() != GRAPH_SUCCESS) || (input_y_desc.IsValid() != GRAPH_SUCCESS) ||
      (output_z_desc.IsValid() != GRAPH_SUCCESS)) {
    std::cerr << __FILE__ << ":" << __LINE__ << " input/output desc is invalid when building compile key"
              << std::endl;
    return {};
  }

  std::ostringstream builder;
  AppendBinaryKeyPartWithShape(builder, "x1", input_x_desc.GetDataType(), input_x_desc.GetOriginFormat(),
                               input_x_desc.GetFormat(), input_x_desc.GetOriginShape(), input_x_desc.GetShape());
  builder << ";";
  AppendBinaryKeyPartWithShape(builder, "x2", input_y_desc.GetDataType(), input_y_desc.GetOriginFormat(),
                               input_y_desc.GetFormat(), input_y_desc.GetOriginShape(), input_y_desc.GetShape());
  builder << ";";
  AppendBinaryKeyPartWithShape(builder, "y", output_z_desc.GetDataType(), output_z_desc.GetOriginFormat(),
                               output_z_desc.GetFormat(), output_z_desc.GetOriginShape(), output_z_desc.GetShape());
  return builder.str();
}

std::string BuildRuntimeBinaryKey(const gert::Tensor *input_x,
                                  const gert::Tensor *input_y,
                                  const gert::Tensor *output_z) {
  if ((input_x == nullptr) || (input_y == nullptr) || (output_z == nullptr)) {
    std::cerr << __FILE__ << ":" << __LINE__ << " input/output tensor is null when building runtime key, input_x: "
              << input_x << ", input_y: " << input_y << ", output_z: " << output_z << std::endl;
    return {};
  }

  std::ostringstream builder;
  AppendBinaryKeyPartWithShape(builder, "x1", input_x->GetDataType(), input_x->GetOriginFormat(),
                               input_x->GetStorageFormat(), input_x->GetShape().GetOriginShape(),
                               input_x->GetShape().GetStorageShape());
  builder << ";";
  AppendBinaryKeyPartWithShape(builder, "x2", input_y->GetDataType(), input_y->GetOriginFormat(),
                               input_y->GetStorageFormat(), input_y->GetShape().GetOriginShape(),
                               input_y->GetShape().GetStorageShape());
  builder << ";";
  AppendBinaryKeyPartWithShape(builder, "y", output_z->GetDataType(), output_z->GetOriginFormat(),
                               output_z->GetStorageFormat(), output_z->GetShape().GetOriginShape(),
                               output_z->GetShape().GetStorageShape());
  return builder.str();
}
}  // namespace

class AddCustom : public EagerExecuteOp, public CompilableOp, public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Execute started, kernel binary count: " << device_elves_.size()
              << std::endl;
    if (device_elves_.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " device_elves_ is empty " << std::endl;
      return GRAPH_FAILED;
    }
    // 获取算子输入 Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    if ((input_x == nullptr) || (input_y == nullptr)) {
      std::cerr << __FILE__ << ":" << __LINE__ << " input tensor is null, input_x: " << input_x
                << ", input_y: " << input_y << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " input tensors obtained, input_x addr: " << input_x->GetAddr()
              << ", input_y addr: " << input_y->GetAddr() << std::endl;

    // 申请输出内存
    const gert::StorageShape &output_shape = input_x->GetShape();

    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);
    const auto key = BuildRuntimeBinaryKey(input_x, input_y, output_z);
    if (key.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to build runtime binary key" << std::endl;
      return GRAPH_FAILED;
    }
    const auto binary_it = device_elves_.find(key);
    if (binary_it == device_elves_.end()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to find kernel binary for key: " << key
                << std::endl;
      return GRAPH_FAILED;
    }
    const auto &device_elf = binary_it->second;
    std::cout << __FILE__ << ":" << __LINE__ << " selected kernel binary key: " << key
              << ", bin size: " << device_elf.size() << std::endl;
    // 从二进制数据中获取 Kernel 句柄
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption binary_load_option;
    aclrtBinaryLoadOptions binary_load_options;

    binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;

    binary_load_options.numOpt = 1;
    binary_load_options.options = &binary_load_option;

    CHECK_ACL(aclrtBinaryLoadFromData(device_elf.data(), device_elf.size(), &binary_load_options, &bin_handle));
    std::cout << __FILE__ << ":" << __LINE__ << " binary loaded successfully, size: " << device_elf.size()
              << std::endl;

    CHECK_ACL(aclrtBinaryGetFunction(bin_handle, "add_custom", &func_handle));
    std::cout << __FILE__ << ":" << __LINE__ << " function add_custom obtained successfully" << std::endl;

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
    const auto key = BuildCompileBinaryKey(ctx);
    if (key.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to build compile binary key" << std::endl;
      return GRAPH_FAILED;
    }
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
    aclrtcProg prog = nullptr;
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
    KernelBinary device_elf(binDataSizeRet);
    CHECK_ACL(aclrtcGetBinData(prog, reinterpret_cast<char *>(device_elf.data())));
    const auto existing_binary = device_elves_.find(key);
    if (existing_binary == device_elves_.end()) {
      device_elves_.emplace(key, std::move(device_elf));
      std::cout << __FILE__ << ":" << __LINE__ << " stored new kernel binary, key: " << key
                << ", kernel binary count: " << device_elves_.size() << std::endl;
    } else if (existing_binary->second == device_elf) {
      std::cout << __FILE__ << ":" << __LINE__ << " duplicated compile result for key: " << key
                << ", keep existing kernel binary" << std::endl;
    } else {
      std::cerr << __FILE__ << ":" << __LINE__ << " compile binary key collision, key: " << key
                << ". Current sample already keys by dtype/format/shape, so this indicates binary inconsistency."
                << std::endl;
      aclrtcDestroyProg(&prog);
      return GRAPH_FAILED;
    }
    aclrtcDestroyProg(&prog);
    std::cout << __FILE__ << ":" << __LINE__ << " Compile completed successfully" << std::endl;
    return GRAPH_SUCCESS;
  };

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize started, kernel binary count: " << device_elves_.size()
              << std::endl;
    const auto ret = kernel_binary_map_utils::Serialize(device_elves_, buffer);
    if (ret != GRAPH_SUCCESS) {
      return ret;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize completed, buffer size: " << buffer.size() << std::endl;
    return ret;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize started, buffer size: " << buffer.size() << std::endl;
    const auto ret = kernel_binary_map_utils::Deserialize(buffer, device_elves_);
    if (ret != GRAPH_SUCCESS) {
      return ret;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize completed, kernel binary count: "
              << device_elves_.size() << std::endl;
    return ret;
  }

 private:
  KernelBinaryMap device_elves_;
};

REG_AUTO_MAPPING_OP(AddCustom);
