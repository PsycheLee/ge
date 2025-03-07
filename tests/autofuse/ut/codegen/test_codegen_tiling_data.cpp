#include "gtest/gtest.h"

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
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"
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
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n\n"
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
