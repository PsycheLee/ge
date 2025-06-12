#include "e2e_load_abs_store.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "ascgraph_info_complete.h"
#include "ascir_utils.h"
#define private public
#include "optimize.h"
#undef private
#include "codegen.h"
#include "e2e_common.h"

using namespace ascir;

class E2E_LoadAbsStore : public ::testing::Test {
 protected:
  optimize::Optimizer optimizer;
  codegen::Codegen codegen;

  E2E_LoadAbsStore() : optimizer(optimize::OptimizerOptions{}), codegen(codegen::CodegenOptions{.tiling_lib_path="asdf",.tiling_lib_codegen_symbol="as"}) {}
};

TEST_F(E2E_LoadAbsStore, ConstructGraphWithAscir) {
  ge::AscGraph test_graph("test_load_abs_store");
  LoadAbsStore_BeforeAutofuse(test_graph);
  GTEST_SKIP() << "Compare expect graph ir info here";
}

TEST_F(E2E_LoadAbsStore, GetApiInfo) {
  ge::AscGraph expect_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(expect_graph);

  ge::AscGraph expect_optimize_graph("expect_optimize_graph");
  expect_optimize_graph.CopyFrom(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_optimize_graph);

  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);

  ge::AscGraph test_optimize_graph("test_optimize_graph");
  test_optimize_graph.CopyFrom(test_graph);
  optimize::AscGraphInfoComplete::CompleteApiInfo(test_optimize_graph);

  EXPECT_EQ(utils::DebugHintGraphStr(test_graph), utils::DebugHintGraphStr(expect_graph));
}

TEST_F(E2E_LoadAbsStore, BufQueAlloc) {
  ge::AscGraph expect_graph("expect_graph");
  LoadAbsStore_BeforeAutofuse(expect_graph);
  LoadAbsStore_AfterInferOutput(expect_graph);
  AssignDefaultIoIndex(expect_graph);

  ge::AscGraph expect_optimize_graph("expect_optimize_graph");
  expect_optimize_graph.CopyFrom(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_optimize_graph);

  ge::AscGraph expect_impl_graph("test_impl_graph");
  expect_impl_graph.CopyFrom(expect_optimize_graph);
  LoadAbsStore_AfterScheduler(expect_impl_graph);
  LoadAbsStore_AfterQueBufAlloc(expect_impl_graph);

  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);
  AssignDefaultIoIndex(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);

  optimizer.BufQueAlloc(test_graph, test_impl_graphs);

  EXPECT_EQ(utils::DebugHintGraphStr(expect_impl_graph), utils::DebugHintGraphStr(test_impl_graphs[0]));
}

TEST_F(E2E_LoadAbsStore, Codegen_Proto)
{
  ge::AscGraph test_graph("LoadAbsStore");
  LoadAbsStore_BeforeAutofuse(test_graph);

  auto proto_code = codegen.GenerateProto(test_graph);
  std::cout << proto_code << std::endl;

  auto result = nlohmann::json::parse(proto_code);
  auto op = result;
  EXPECT_EQ(op["op"], "LoadAbsStore");
  EXPECT_EQ(op["language"], "cpp");

  auto input = op["input_desc"][0];
  EXPECT_EQ(input["name"], "x");
  EXPECT_EQ(input["param_type"], "required");
  EXPECT_EQ(input["type"][0], "fp16");
  EXPECT_EQ(input["format"][0], "ND");

  //auto output = op["output_desc"][0];
  //EXPECT_EQ(output["name"], "y");
  //EXPECT_EQ(output["param_type"], "required");
  //EXPECT_EQ(output["type"][0], "fp16");
  //EXPECT_EQ(output["format"][0], "ND");
}

TEST_F(E2E_LoadAbsStore, Codegen_TilingData)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  FusedScheduledResult fused_schedule_result;
  auto tiling_data_code = codegen.GenerateTilingData(fused_schedule_result);
  EXPECT_EQ(tiling_data_code, string{
    "#ifndef __Autofuse_Tiling_Data_H__\n"
    "#define __Autofuse_Tiling_Data_H__\n"
    "#include <stdint.h>\n"
    "#ifdef AUTO_FUSE_DEVICE\n"
    "#include \"kernel_operator.h\"\n"
    "#endif\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; } \\\n"
    "  inline type* get_addr_##name() {return &name;}\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"
    "#ifndef AUTO_FUSE_DEVICE\n"
    "namespace optiling {\n"
    "struct ConfusionTransposeTiling {\n"
    "uint32_t param0;\n"
    "uint32_t param1;\n"
    "uint32_t param2;\n"
    "uint32_t param3;\n"
    "uint32_t param4;\n"
    "uint32_t param5;\n"
    "uint32_t param6;\n"
    "uint32_t param7;\n"
    "uint32_t param8;\n"
    "uint32_t param9;\n"
    "uint32_t param10;\n"
    "uint32_t param11;\n"
    "uint32_t param12;\n"
    "uint32_t param13;\n"
    "uint32_t param14;\n"
    "uint32_t param15;\n"
    "uint32_t param16;\n"
    "uint32_t param17;\n"
    "};\n"
    "};\n"
    "#endif\n"
    "\n"
    "BEGIN_TILING_DATA_DEF(AutofuseTilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "\n"
    "END_TILING_DATA_DEF;\n\n"
    "struct AutofuseTilingDataPerf {\n"
    "  AutofuseTilingData tiling_data;\n"
    "  double best_perf;\n"
    "};\n"
    "#endif\n"
    });
}

TEST_F(E2E_LoadAbsStore, Codegen_Tiling_With_Lambda)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  std::string s0_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s1_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s2_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";

  std::map<std::string, std::string> shape_info = {{"s0", s0_source},
                                                   {"s1", s1_source},
                                                   {"s2", s2_source}};
  FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(test_graph.GetName().c_str());
  std::vector<ScheduledResult> schedule_results;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  auto tiling_code = codegen.GenerateTiling(fused_schedule_result, shape_info);
  std::string expect_code = R"(#include <stdexcept>
#include <sstream>
#include "autofuse_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/kernel_context.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "platform/platform/platform_infos_def.h"
#include "platform_ascendc.h"
#endif

namespace optiling {
extern "C" bool GetTiling(AutofuseTilingData& tiling_data, int32_t tilingCaseId=-1) {
  return true;
}
}

extern "C" size_t GetTilingDataSize()
{
  return sizeof(AutofuseTilingData);
}

extern "C" int64_t AutofuseTiling(AutofuseTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size)
{
  tiling->set_block_dim(aiv_num);
  tiling->set_ub_size(ub_size);
  if (!optiling::GetTiling(*tiling, -1)) {
      return -1;
  }
  *blockDim = tiling->get_block_dim();
  *workspaceSize = 0;

  return 0;
}

#ifndef __CCE_KT_TEST__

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

)";
  EXPECT_EQ(tiling_code, expect_code);
}
