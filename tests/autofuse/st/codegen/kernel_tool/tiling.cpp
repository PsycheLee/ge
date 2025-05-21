#include <stdexcept>
#include "autofuse_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/kernel_context.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "platform/platform/platform_infos_def.h"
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
}
extern "C" ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)
{
  auto extend_context = reinterpret_cast<const gert::KernelContext *>(context);
  auto input_size = extend_context->GetInputNum();
  auto platform = extend_context->GetInputValue<fe::PlatFormInfos *>(input_size - 1);
  auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);
  static bool not_init = true;
  static uint32_t aiv_num = 0;
  static uint64_t ub_size = (184 * 1024);
  if (not_init) {
    not_init = false;
    aiv_num = ascendc_platform.GetCoreNumAiv();
    ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  }
  auto tiling_data =  context->GetTilingData<AutofuseTilingData>();
  uint32_t workspace_size;
  uint64_t block_dim;
  auto ret = AutofuseTiling(tiling_data, &workspace_size, &block_dim, aiv_num, (uint32_t)ub_size);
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
