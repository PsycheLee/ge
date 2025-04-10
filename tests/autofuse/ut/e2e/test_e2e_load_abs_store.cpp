#include "e2e_load_abs_store.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "ascgraph_info_complete.h"
#include "ascir_utils.h"
#include "optimize.h"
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

TEST_F(E2E_LoadAbsStore, AutoScheduler) {
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  ge::AscGraph test_optimize_graph("test_optimize_graph");
  test_optimize_graph.CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_optimize_graph);

  std::vector<ge::AscGraph> test_impl_graphs;
  optimizer.AutoScheduler(test_graph, test_optimize_graph, test_impl_graphs);
  ASSERT_TRUE(!test_impl_graphs.empty());
  auto& result_graph = test_impl_graphs[0];

  ge::AscGraph expect_graph("expect_graph");
  LoadAbsStore_BeforeAutofuse(expect_graph);
  LoadAbsStore_AfterInferOutput(expect_graph);

  ge::AscGraph expect_optimize_graph("expect_optimize_graph");
  expect_optimize_graph.CopyFrom(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_optimize_graph);
  EXPECT_TRUE(!utils::DebugHintGraphStr(result_graph).empty());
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

  std::vector<ScheduleResult> schedule_results;
  auto tiling_data_code = codegen.GenerateTilingData(test_graph, schedule_results);
  EXPECT_EQ(tiling_data_code, string{
    "#ifndef __test_graph_Tiling_Data_H__\n"
    "#define __test_graph_Tiling_Data_H__\n"
    "#include <stdint.h>\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n\n"
    "BEGIN_TILING_DATA_DEF(test_graphTilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "END_TILING_DATA_DEF;\n\n"
    "#endif\n"
    });
}

TEST_F(E2E_LoadAbsStore, Codegen_Tiling)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  std::map<std::string, std::string> shape_info = {
    {"s0", "GetDimValueFromGraphInputData(0, 0)"},
    {"s1", "GetDimValueFromGraphInputData(0, 1)"},
    {"s2", "GetDimValueFromGraphInputData(1, 0)"}
  };
  std::vector<ScheduleResult> schedule_results;
  auto tiling_code = codegen.GenerateTiling(test_graph, schedule_results, shape_info);
  EXPECT_EQ(tiling_code, std::string{
      "#include <stdexcept>\n"
      "#include \"test_graph_tiling_data.h\"\n"
      "#ifndef __CCE_KT_TEST__\n"
      "#include \"register/op_def_registry.h\"\n"
      "#include \"exe_graph/runtime/infer_shape_context.h\"\n"
      "#include \"exe_graph/runtime/kernel_context.h\"\n"
      "#include \"platform/platform/platform_infos_def.h\"\n"
      "#include \"platform_ascendc.h\"\n"
      "#endif\n"
      "\n"
      "namespace optiling {\n"
      "extern \"C\" bool GetTiling(test_graphTilingData& tiling_data, int32_t tilingCaseId=-1) {\n"
      "  return true;\n"
      "}\n"
      "}\n"
      "\n"
      "#ifndef __CCE_KT_TEST__\n"
      "extern \"C\" size_t GetTilingDataSize()\n"
      "{\n"
      "  return sizeof(test_graphTilingData);\n"
      "}\n"
      "\n"
      "extern \"C\" ge::graphStatus test_graphTilingFunc(uint32_t s0, uint32_t s1, uint32_t s2, test_graphTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size)\n"
      "{\n"
      "  tiling->set_s0(s0);\n"
      "  tiling->set_s1(s1);\n"
      "  tiling->set_s2(s2);\n"
      "  tiling->set_block_dim(aiv_num);\n"
      "  tiling->set_ub_size(ub_size);\n"
      "  if (!optiling::GetTiling(*tiling, -1)) {return ge::GRAPH_FAILED;}\n"
      "  *blockDim = tiling->get_block_dim();\n"
      "  *workspaceSize = 32 * 1024;\n"
      "\n"
      "  return ge::GRAPH_SUCCESS;\n"
      "}\n"
      "\n"
      "\n"
      "namespace gert {\n"
      "  class TilingSymbolEvalContext : public TilingContext {\n"
      "    public:\n"
      "      int64_t GetDimValueFromGraphInputData(const int64_t index, const int64_t dim_index) {\n"
      "        auto *shape = GetInputPointer<Shape>(index);\n"
      "        if (shape == nullptr) {\n"
      "          return Shape::kInvalidDimValue;\n"
      "        }\n"
      "        return shape->GetDim(dim_index);\n"
      "      }\n"
      "      const gert::Tensor *GetGraphInputTensor(size_t data_index) const {\n"
      "        auto *tensor = GetInputPointer<gert::Tensor>(data_index);\n"
      "        if (tensor == nullptr) {\n"
      "          return nullptr;\n"
      "        }\n"
      "        return tensor;\n"
      "      }\n"
      "  };\n"
      "}\n"
      "extern \"C\" ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)\n"
      "{\n"
      "  auto extend_context = reinterpret_cast<const gert::KernelContext  *>(context);\n"
      "  auto input_size = extend_context->GetInputNum();\n"
      "  auto platform = extend_context->GetInputValue<fe::PlatFormInfos *>(input_size - 1);\n"
      "  auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);\n"
      "  auto aiv_num = ascendc_platform.GetCoreNumAiv();\n"
      "  uint64_t ub_size = (184 * 1024);\n"
      "  ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);\n"
      "  auto s0 = context->GetDimValueFromGraphInputData(0, 0);\n"
      "  auto s1 = context->GetDimValueFromGraphInputData(0, 1);\n"
      "  auto s2 = context->GetDimValueFromGraphInputData(1, 0);\n"
      "  auto tiling_data =  context->GetTilingData<test_graphTilingData>();\n"
      "  uint32_t workspace_size;\n"
      "  uint64_t block_dim;\n"
      "  auto ret = test_graphTilingFunc(s0, s1, s2, tiling_data, &workspace_size, &block_dim, aiv_num, (uint32_t)ub_size);\n"
      "  context->SetBlockDim(block_dim);\n"
      "  *context->GetWorkspaceSizes(1) = workspace_size;\n"
      "  return ret;\n"
      "}\n"
      "\n"
      "\n"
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
  std::vector<ScheduleResult> schedule_results;
  auto tiling_code = codegen.GenerateTiling(test_graph, schedule_results, shape_info);
  std::string expect_code = R"(#include <stdexcept>
#include "test_graph_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/kernel_context.h"
#include "platform/platform/platform_infos_def.h"
#include "platform_ascendc.h"
#endif

namespace optiling {
extern "C" bool GetTiling(test_graphTilingData& tiling_data, int32_t tilingCaseId=-1) {
  return true;
}
}

#ifndef __CCE_KT_TEST__
extern "C" size_t GetTilingDataSize()
{
  return sizeof(test_graphTilingData);
}

extern "C" ge::graphStatus test_graphTilingFunc(uint32_t s0, uint32_t s1, uint32_t s2, test_graphTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size)
{
  tiling->set_s0(s0);
  tiling->set_s1(s1);
  tiling->set_s2(s2);
  tiling->set_block_dim(aiv_num);
  tiling->set_ub_size(ub_size);
  if (!optiling::GetTiling(*tiling, -1)) {return ge::GRAPH_FAILED;}
  *blockDim = tiling->get_block_dim();
  *workspaceSize = 32 * 1024;

  return ge::GRAPH_SUCCESS;
}


namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      int64_t GetDimValueFromGraphInputData(const int64_t index, const int64_t dim_index) {
        auto *shape = GetInputPointer<Shape>(index);
        if (shape == nullptr) {
          return Shape::kInvalidDimValue;
        }
        return shape->GetDim(dim_index);
      }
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
  auto extend_context = reinterpret_cast<const gert::KernelContext  *>(context);
  auto input_size = extend_context->GetInputNum();
  auto platform = extend_context->GetInputValue<fe::PlatFormInfos *>(input_size - 1);
  auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);
  auto aiv_num = ascendc_platform.GetCoreNumAiv();
  uint64_t ub_size = (184 * 1024);
  ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  auto s0 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  auto s1 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  auto s2 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  auto tiling_data =  context->GetTilingData<test_graphTilingData>();
  uint32_t workspace_size;
  uint64_t block_dim;
  auto ret = test_graphTilingFunc(s0, s1, s2, tiling_data, &workspace_size, &block_dim, aiv_num, (uint32_t)ub_size);
  context->SetBlockDim(block_dim);
  *context->GetWorkspaceSizes(1) = workspace_size;
  return ret;
}


#endif
)";
  EXPECT_EQ(tiling_code, expect_code);
}
