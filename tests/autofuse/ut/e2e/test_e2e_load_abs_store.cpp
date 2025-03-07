#include "e2e_load_abs_store.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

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

TEST_F(E2E_LoadAbsStore, InferOutput) {
  ge::AscGraph test_graph("test_load_abs_store");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  ge::AscGraph expected_graph("test_load_abs_store");
  LoadAbsStore_BeforeAutofuse(expected_graph);
  this->optimizer.InferOutput(expected_graph);

  EXPECT_EQ(utils::DebugHintGraphStr(test_graph), utils::DebugHintGraphStr(expected_graph));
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
  optimizer.GetApiInfo(test_graph, test_optimize_graph);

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
    {"s0", "GetDimValueFromGraphInputData(0, 0);"},
    {"s1", "GetDimValueFromGraphInputData(0, 1);"},
    {"s2", "GetDimValueFromGraphInputData(1, 0);"}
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
      "#endif\n"
      "\n"
      "namespace optiling {\n"
      "extern \"C\" bool GetTiling(test_graphTilingData& tiling_data, int32_t tilingCaseId=-1) {\n"
      "  return true;\n"
      "}\n"
      "}\n"
      "\n"
      "#ifndef __CCE_KT_TEST__\n"
      "extern \"C\" ge::graphStatus test_graphTilingFunc(uint32_t s0, uint32_t s1, uint32_t s2, test_graphTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim)\n"
      "{\n"
      "  tiling->set_block_dim(48);\n"
      "  tiling->set_s0(s0);\n"
      "  tiling->set_s1(s1);\n"
      "  tiling->set_s2(s2);\n"
      "\n"
      "  tiling->set_ub_size(184*1024);\n"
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
      "  };\n"
      "}\n"
      "extern \"C\" ge::graphStatus test_graph_tiling_func_v2(gert::TilingSymbolEvalContext *context)\n"
      "{\n"
      "  auto s0 = context->GetDimValueFromGraphInputData(0, 0);\n"
      "  auto s1 = context->GetDimValueFromGraphInputData(0, 1);\n"
      "  auto s2 = context->GetDimValueFromGraphInputData(1, 0);\n"
      "  auto kernel_context =  reinterpret_cast<gert::KernelContext *>(context);\n"
      "  uint32_t workspace_size;\n"
      "  uint64_t block_dim;\n"
      "  auto tiling_data_ptr = kernel_context->GetOutputPointer<gert::TilingData *>(gert::TilingContext::kOutputTilingData);\n"
      "  if (tiling_data_ptr == nullptr) {return ge::FAILED;}\n"
      "  auto tiling_data_holder = gert::TilingData::CreateCap(sizeof(test_graphTilingData));\n"
      "  *tiling_data_ptr = reinterpret_cast<gert::TilingData *>(tiling_data_holder.get());\n"
      "  auto ret = test_graphTilingFunc(s0, s1, s2, reinterpret_cast<test_graphTilingData *>(tiling_data_holder.get()), &workspace_size, &block_dim);\n"
      "  context->SetBlockDim(block_dim);\n"
      "  *context->GetWorkspaceSizes(0) = workspace_size;\n"
      "  return ret;\n"
      "}\n"
      "\n"
      "\n"
      "extern \"C\" uint32_t aclrtlaunch_test_graph(...);\n"
      "void init_test_graph(void)\n"
      "{  aclrtlaunch_test_graph(0);  }\n"
      "extern \"C\" uint32_t ascgen_launch_test_graph(uint32_t blockDim, void* stream, void** input_data, int32_t input_num, void** output_data, int32_t output_num, void* workspace, void* tiling_data)\n"
      "{\n"
      "  return aclrtlaunch_test_graph(blockDim, stream, input_data[0], output_data[0], workspace, (test_graphTilingData*)tiling_data);\n"
      "}\n"
      "\n"
      "#endif\n"
  });
}
