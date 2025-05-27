#include "gtest/gtest.h"

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "codegen_tiling_data.h"


class TestCodegenTilingData : public testing::Test, public codegen::TilingData {
 protected:
  TestCodegenTilingData() : codegen::TilingData("TestKernel", "TilingData") {}
};

TEST_F(TestCodegenTilingData, ClassBegin) {
  EXPECT_EQ(this->ClassBegin("TestKernelTilingData", ""), "BEGIN_TILING_DATA_DEF(TestKernelTilingData)");
}

TEST_F(TestCodegenTilingData, ClassEnd) {
  EXPECT_EQ(this->ClassEnd(), "END_TILING_DATA_DEF;");
}

TEST_F(TestCodegenTilingData, DataFieldDefine) {
  ge::SizeVar s0(ge::Symbol("s0"));
  EXPECT_EQ(this->DataFieldDefine(s0), "TILING_DATA_FIELD_DEF(uint32_t, s0);");
}

TEST_F(TestCodegenTilingData, ClassRegister) {
  EXPECT_EQ(this->ClassRegister(), "REGISTER_TILING_DATA_CLASS(TestKernel, TilingData)");
}

TEST_F(TestCodegenTilingData, SingleGroupGenerateTilingData) {
  ge::AscGraph graph0("test_graph0");
  graph0.CreateSizeVar("s0");
  graph0.CreateSizeVar("s1");

  ge::AscGraph graph1("test_graph1");
  graph1.CreateSizeVar("s1");
  graph1.CreateSizeVar("s2");

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);
  impl_graphs.push_back(graph1);

  std::vector<ascir::ScheduleResult> schedule_results;
  ascir::ScheduleResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);
  EXPECT_EQ(this->Generate(schedule_results), std::string{
    "#ifndef __TestKernel_Tiling_Data_H__\n"
    "#define __TestKernel_Tiling_Data_H__\n"
    "#include <stdint.h>\n"
    "#ifdef AUTO_FUSE_DEVICE\n"
    "#include \"kernel_operator.h\"\n"
    "#endif\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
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
    "BEGIN_TILING_DATA_DEF(TestKernelTilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s0);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s1);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s2);\n"
    "END_TILING_DATA_DEF;\n\n"
    "#endif\n"
  });
}


TEST_F(TestCodegenTilingData, MultiGroupGenerateTilingData) {
  ge::AscGraph graph0("test_graph0");
  graph0.CreateSizeVar("s0");
  graph0.CreateSizeVar("s1");

  ge::AscGraph graph1("test_graph1");
  graph1.CreateSizeVar("s1");
  graph1.CreateSizeVar("s2");

  ge::AscGraph graph2("test_graph2");
  graph2.CreateSizeVar("s0");
  graph2.CreateSizeVar("s1");

  ge::AscGraph graph3("test_graph3");
  graph3.CreateSizeVar("s1");
  graph3.CreateSizeVar("s2");

  ge::AscGraph graph4("test_graph4");
  graph4.CreateSizeVar("s0");
  graph4.CreateSizeVar("s1");

  ge::AscGraph graph5("test_graph5");
  graph5.CreateSizeVar("s1");
  graph5.CreateSizeVar("s2");

  // schedule_result0
  std::vector<ascir::ImplGraph> impl_graphs0;
  impl_graphs0.push_back(graph0);
  impl_graphs0.push_back(graph1);

  // schedule_result1 schedule_group0
  std::vector<ascir::ImplGraph> impl_graphs1;
  impl_graphs1.push_back(graph2);
  impl_graphs1.push_back(graph3);

  // schedule_result1 schedule_group1
  std::vector<ascir::ImplGraph> impl_graphs2;
  impl_graphs2.push_back(graph4);
  impl_graphs2.push_back(graph5);

  std::vector<ascir::ScheduleResult> schedule_results;
  ascir::ScheduleResult schedule_result0;
  ascir::ScheduleGroup schedule_group0;
  schedule_group0.impl_graphs = impl_graphs0;
  schedule_result0.schedule_groups.push_back(schedule_group0);
  schedule_results.push_back(schedule_result0);

  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleGroup schedule_group10;
  schedule_group10.impl_graphs = impl_graphs1;
  ascir::ScheduleGroup schedule_group11;
  schedule_group11.impl_graphs = impl_graphs2;
  schedule_result1.schedule_groups.push_back(schedule_group10);
  schedule_result1.schedule_groups.push_back(schedule_group11);
  schedule_results.push_back(schedule_result1);

  EXPECT_EQ(this->Generate(schedule_results), std::string{
    "#ifndef __TestKernel_Tiling_Data_H__\n"
    "#define __TestKernel_Tiling_Data_H__\n"
    "#include <stdint.h>\n"
    "#ifdef AUTO_FUSE_DEVICE\n"
    "#include \"kernel_operator.h\"\n"
    "#endif\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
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
    "BEGIN_TILING_DATA_DEF(ScheduleResult0G0TilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s0);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s1);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s2);\n"
    "END_TILING_DATA_DEF;\n\n"
    "BEGIN_TILING_DATA_DEF(ScheduleResult1G0TilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s0);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s1);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s2);\n"
    "END_TILING_DATA_DEF;\n\n"
    "BEGIN_TILING_DATA_DEF(ScheduleResult1G1TilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s0);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s1);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, s2);\n"
    "END_TILING_DATA_DEF;\n\n"
    "BEGIN_TILING_DATA_DEF(TestKernelTilingData)\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
    "  TILING_DATA_FIELD_DEF_STRUCT(ScheduleResult0G0TilingData, schedule_result0_g0_tiling_data);\n"
    "  TILING_DATA_FIELD_DEF_STRUCT(ScheduleResult1G0TilingData, schedule_result1_g0_tiling_data);\n"
    "  TILING_DATA_FIELD_DEF_STRUCT(ScheduleResult1G1TilingData, schedule_result1_g1_tiling_data);\n"
    "END_TILING_DATA_DEF;\n\n"
    "#endif\n"
  });
}


TEST_F(TestCodegenTilingData, AddApiTilingData) {
    ge::AscGraph graph("test_graph");

    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    /* x是否需要指定位宽，调度API函数需要指定 */
    ge::ascir_op::Transpose transpose_op("Transpose");
    graph.AddNode(transpose_op);

    /* TODO：perm成员赋值方式 */
    //transpose_op.perm = std::vector<int32>{0, 2, 1};

    *transpose_op.y.axis = {z1.id, z0.id};

    auto transpose = graph.FindNode("Transpose");
    transpose->attr.api.compute_type = ge::ComputeType::kComputeTranspose;
    transpose->attr.api.type = ge::ApiType::kAPITypeCompute;
    transpose->attr.api.unit = ge::ComputeUnit::kUnitVector;

    /* TODO:不配置循环轴 */
    transpose->attr.sched.loop_axis = z0.id;

    /* TODO：新增perm节点 ？？ */
    transpose->outputs[0].attr.vectorized_axis = {z1.id, z0.id};
    transpose->outputs[0].attr.dtype = ge::DT_FLOAT;
    transpose->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
    transpose->outputs[0].attr.mem.tensor_id = 1;
    transpose->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
    transpose->outputs[0].attr.que.id = 2;
    transpose->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    codegen::Tiler tiler;
    codegen::TPipe tpipe("tpipe", tiler);

    /*  TODO：AddTensor只需要add输出吗？ Perm是否需要体现 */
    tpipe.AddTensor(transpose->outputs[0]);

    tiler.AddAxis(z0);
    tiler.AddAxis(z1);
    tiler.AddSizeVar(ge::SizeVar(s0));
    tiler.AddSizeVar(ge::SizeVar(s1));
    tiler.SetTilingCaseId(0);
    codegen::ApiTensor x;

    std::stringstream ss;
    uint32_t tiling_case_id = 0;
    std::string tilingString;
    codegen::TilingData::AddApiTilingData(graph, ss, tiling_case_id);
    tilingString = ss.str();

    EXPECT_EQ(tilingString, std::string{
            "#ifndef AUTO_FUSE_DEVICE\n"
            "TILING_DATA_FIELD_DEF_STRUCT(optiling::ConfusionTransposeTiling, Transpose_tilingData_0);\n"
            "#else\n"
            "TILING_DATA_FIELD_DEF_STRUCT(ConfusionTransposeTiling, Transpose_tilingData_0);\n"
            "#endif\n"
    });
}
