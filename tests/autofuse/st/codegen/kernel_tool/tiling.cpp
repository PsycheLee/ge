#include <stdexcept>
#include "autofuse_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/kernel_context.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "platform/platform_infos_def.h"
#include "platform_ascendc.h"
#endif

extern "C" void GetTiling(AutofuseTilingData& tiling_data) {
  tiling_data.set_block_dim(48);
  tiling_data.schedule_result0_g0_tiling_data.set_block_dim(48);
  tiling_data.schedule_result0_g0_tiling_data.set_z0z1Tb_size(tiling_data.schedule_result0_g0_tiling_data.get_s0() * tiling_data.schedule_result0_g0_tiling_data.get_s1() / 4 / 48 + 1);
  tiling_data.schedule_result0_g0_tiling_data.set_z1t_size(4);
  tiling_data.schedule_result1_g0_tiling_data.set_block_dim(48);
  tiling_data.schedule_result1_g0_tiling_data.set_z0z1Tb_size(tiling_data.schedule_result1_g0_tiling_data.get_s0() * tiling_data.schedule_result1_g0_tiling_data.get_s1() / 4 / 48 + 1);
  tiling_data.schedule_result1_g0_tiling_data.set_z1t_size(4);
}
#ifndef __CCE_KT_TEST__
extern "C" size_t GetTilingDataSize()
{
  return sizeof(AutofuseTilingData);
}

extern "C" int64_t AutofuseTiling(AutofuseTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size)
{
  tiling->set_block_dim(aiv_num);
  tiling->set_ub_size(ub_size);
  if (!optiling::GetTiling(*tiling, -1)) {return ge::GRAPH_FAILED;}
  *blockDim = tiling->get_block_dim();
  *workspaceSize = 0;

  return ge::GRAPH_SUCCESS;
}


namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
  public:
    const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
      auto *tensor = GetInputPointer<gert::Tensor>(data_index);
      if (tensor == nullptr) {
        return nullptr;
      }
      return tensor;
    }
  };

  class SymbolTilingParseContext : public KernelContext {
  public:
    fe::PlatFormInfos *GetPlatFormInfos() const {
      auto platform = GetInputValue<fe::PlatFormInfos *>(0);
      if (platform == nullptr) {
        return nullptr;
      }
      return platform;
    }
  };
}

struct AfTilingParseData{
  uint32_t aiv_num;
  uint64_t ub_size;
};

extern "C" ge::graphStatus TilingParse(gert::SymbolTilingParseContext *context) {
  auto platform = context->GetPlatFormInfos();
  if (platform == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);

  uint32_t aiv_num = 0;
  uint64_t ub_size = (184 * 1024);

  aiv_num = ascendc_platform.GetCoreNumAiv();
  ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

  auto extend_context = reinterpret_cast<gert::KernelContext *>(context);
  auto tiling_parse_data_av = extend_context->GetOutput(0);
  if (tiling_parse_data_av == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto tiling_parse_data_ptr = new (std::nothrow) uint8_t[sizeof(AfTilingParseData)];
  if (tiling_parse_data_ptr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  tiling_parse_data_av->SetWithDefaultDeleter<uint8_t[]>(tiling_parse_data_ptr);

  auto tiling_parse_data = extend_context->GetOutputPointer<AfTilingParseData *>(0);
  (*tiling_parse_data)->aiv_num = aiv_num;
  ub_size -= (ascendc_platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND910_95 && ub_size % 1024 == 0) ? 256 : 0;
  (*tiling_parse_data)->ub_size = ub_size;
  return ge::GRAPH_SUCCESS;
}
extern "C" ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)
{
  auto extend_context = reinterpret_cast<const gert::KernelContext *>(context);
  auto input_size = extend_context->GetInputNum();
  auto parse = extend_context->GetInputValue<AfTilingParseData*>(input_size - 1);
  auto tiling_data =  context->GetTilingData<AutofuseTilingData>();
  uint32_t workspace_size;
  uint64_t block_dim;
  auto ret = AutofuseTiling(tiling_data, &workspace_size, &block_dim, parse->aiv_num, (uint32_t)parse->ub_size);
  context->SetBlockDim(block_dim);
  *context->GetWorkspaceSizes(1) = workspace_size;
  return ret;
}

extern "C" ge::graphStatus GetSymbolTilingCacheKey(gert::TilingSymbolEvalContext *context)
{
  auto kernel_context = reinterpret_cast<gert::KernelContext *>(context);
  auto symbol_src_vec = kernel_context->GetOutputPointer<gert::TypedContinuousVector<int64_t>>(0U);
  if (symbol_src_vec == nullptr) {
    return ge::GRAPH_FAILED;
  }

  symbol_src_vec->SetSize(0);
  return ge::GRAPH_SUCCESS;
}

#endif
