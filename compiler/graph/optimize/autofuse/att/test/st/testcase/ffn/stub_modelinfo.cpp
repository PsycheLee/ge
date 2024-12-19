#include <iostream>
#include "ffn/stub_modelinfo.h"
namespace att {
ModelInfo GenFFNModelInfo() {
  ModelInfo model_info;

  Expr expr_maxTokens = CreateExpr("maxTokens");
  Expr expr_tilem1 = CreateExpr("singlecore_m1");
  Expr expr_tilem2 = CreateExpr("singlecore_m2");
  Expr expr_basem1 = CreateExpr("base_m1");
  Expr expr_basem2 = CreateExpr("base_m2");
  Expr expr_ubm = CreateExpr("ub_m");
  SymVarInfoPtr sym_maxTokens = std::make_shared<SymVarInfo>(expr_maxTokens);
  SymVarInfoPtr sym_tilem1 = std::make_shared<SymVarInfo>(expr_tilem1);
  sym_tilem1->align = 16;
  SymVarInfoPtr sym_basem1 = std::make_shared<SymVarInfo>(expr_basem1);
  sym_basem1->align = 16;
  sym_basem1->related_scope = {HardwareDef::L0C};
  SymVarInfoPtr sym_ubm = std::make_shared<SymVarInfo>(expr_ubm);
  sym_ubm->align = 16;
  sym_ubm->related_scope = {HardwareDef::UB};
  SymVarInfoPtr sym_tilem2 = std::make_shared<SymVarInfo>(expr_tilem2);
  sym_tilem2->align = 16;
  SymVarInfoPtr sym_basem2 = std::make_shared<SymVarInfo>(expr_basem2);
  sym_basem2->align = 16;
  sym_basem2->related_scope = {HardwareDef::L0C};
  AttAxisPtr maxTokens = std::make_shared<AttAxis>();
  AttAxisPtr tilem1 = std::make_shared<AttAxis>();
  AttAxisPtr basem1 = std::make_shared<AttAxis>();
  AttAxisPtr ubm = std::make_shared<AttAxis>();
  AttAxisPtr tilem2 = std::make_shared<AttAxis>();
  AttAxisPtr basem2 = std::make_shared<AttAxis>();

  maxTokens->name = "maxTokens";
  maxTokens->axis_pos = AxisPosition::ORIGIN;
  maxTokens->bind_multicore = false;
  maxTokens->is_last = false;
  maxTokens->is_node_innerest_dim = false;
  maxTokens->size = sym_maxTokens;
  
  tilem1->name = "singlecore_m1";
  tilem1->axis_pos = AxisPosition::INNER;
  tilem1->bind_multicore = true;
  tilem1->is_last = false;
  tilem1->is_node_innerest_dim = false;
  tilem1->size = sym_tilem1;
  tilem1->orig_axis.push_back(maxTokens);
  tilem1->from_axis = {maxTokens};
  
  basem1->name = "base_m1";
  basem1->axis_pos = AxisPosition::INNER;
  basem1->bind_multicore = false;
  basem1->is_last = false;
  basem1->is_node_innerest_dim = false;
  basem1->size = sym_basem1;
  basem1->orig_axis.push_back(maxTokens);
  basem1->from_axis = {tilem1};
  
  ubm->name = "ub_m";
  ubm->axis_pos = AxisPosition::INNER;
  ubm->bind_multicore = false;
  ubm->is_last = true;
  ubm->is_node_innerest_dim = false;
  ubm->size = sym_ubm;
  ubm->orig_axis.push_back(maxTokens);
  ubm->from_axis = {basem1};
  
  tilem2->name = "singlecore_m2";
  tilem2->axis_pos = AxisPosition::INNER;
  tilem2->bind_multicore = true;
  tilem2->is_last = false;
  tilem2->is_node_innerest_dim = false;
  tilem2->size = sym_tilem2;
  tilem2->orig_axis.push_back(maxTokens);
  tilem2->from_axis = {maxTokens};
  
  basem2->name = "base_m2";
  basem2->axis_pos = AxisPosition::INNER;
  basem2->bind_multicore = false;
  basem2->is_last = true;
  basem2->is_node_innerest_dim = false;
  basem2->size = sym_basem2;
  basem2->orig_axis.push_back(maxTokens);
  basem2->from_axis = {tilem2};
  model_info.arg_list.emplace_back(maxTokens);
  model_info.arg_list.emplace_back(tilem1);
  model_info.arg_list.emplace_back(basem1);
  model_info.arg_list.emplace_back(ubm);
  model_info.arg_list.emplace_back(tilem2);
  model_info.arg_list.emplace_back(basem2);

  Expr expr_n1 = CreateExpr("N1");
  Expr expr_tilen1 = CreateExpr("singlecore_n1");
  Expr expr_basen1 = CreateExpr("base_n1");
  SymVarInfoPtr sym_n1 = std::make_shared<SymVarInfo>(expr_n1);
  SymVarInfoPtr sym_tilen1 = std::make_shared<SymVarInfo>(expr_tilen1);
  sym_tilen1->align = 16;
  SymVarInfoPtr sym_basen1 = std::make_shared<SymVarInfo>(expr_basen1);
  sym_basen1->align = 16;
  sym_basen1->related_scope = {HardwareDef::L0C, HardwareDef::UB, HardwareDef::BTBUF};
  AttAxisPtr n1 = std::make_shared<AttAxis>();
  AttAxisPtr tilen1 = std::make_shared<AttAxis>();
  AttAxisPtr basen1 = std::make_shared<AttAxis>();

  n1->name = "N1";
  n1->axis_pos = AxisPosition::ORIGIN;
  n1->bind_multicore = false;
  n1->is_last = false;
  n1->is_node_innerest_dim = false;
  n1->size = sym_n1;

  tilen1->name = "singlecore_n1";
  tilen1->axis_pos = AxisPosition::INNER;
  tilen1->bind_multicore = true;
  tilen1->is_last = false;
  tilen1->is_node_innerest_dim = false;
  tilen1->size = sym_tilen1;
  tilen1->orig_axis.push_back(n1);
  tilen1->from_axis = {n1};
  
  basen1->name = "base_n1";
  basen1->axis_pos = AxisPosition::INNER;
  basen1->bind_multicore = false;
  basen1->is_last = true;
  basen1->is_node_innerest_dim = true;
  basen1->size = sym_basen1;
  basen1->orig_axis.push_back(n1);
  basen1->from_axis = {tilen1};
  model_info.arg_list.emplace_back(n1);
  model_info.arg_list.emplace_back(tilen1);
  model_info.arg_list.emplace_back(basen1);

  Expr expr_k1 = CreateExpr("K1");
  SymVarInfoPtr sym_k1 = std::make_shared<SymVarInfo>(expr_k1);
  AttAxisPtr k1 = std::make_shared<AttAxis>();
  k1->name = "K1";
  k1->axis_pos = AxisPosition::ORIGIN;
  k1->bind_multicore = false;
  k1->is_last = false;
  k1->is_node_innerest_dim = false;
  k1->size = sym_k1;
  model_info.arg_list.emplace_back(k1);

  Expr expr_n2 = CreateExpr("N2");
  Expr expr_tilen2 = CreateExpr("singlecore_n2");
  Expr expr_basen2 = CreateExpr("base_n2");
  SymVarInfoPtr sym_n2 = std::make_shared<SymVarInfo>(expr_n2);
  SymVarInfoPtr sym_tilen2 = std::make_shared<SymVarInfo>(expr_tilen2);
  sym_tilen2->align = 16;
  SymVarInfoPtr sym_basen2 = std::make_shared<SymVarInfo>(expr_basen2);
  sym_basen2->align = 16;
  sym_basen2->related_scope = {HardwareDef::L0C, HardwareDef::BTBUF};
  AttAxisPtr n2 = std::make_shared<AttAxis>();
  AttAxisPtr tilen2 = std::make_shared<AttAxis>();
  AttAxisPtr basen2 = std::make_shared<AttAxis>();
  n2->name = "N2";
  n2->axis_pos = AxisPosition::ORIGIN;
  n2->bind_multicore = false;
  n2->is_last = false;
  n2->is_node_innerest_dim = false;
  n2->size = sym_n2;

  tilen2->name = "singlecore_n2";
  tilen2->axis_pos = AxisPosition::INNER;
  tilen2->bind_multicore = true;
  tilen2->is_last = false;
  tilen2->is_node_innerest_dim = false;
  tilen2->size = sym_tilen2;
  tilen2->orig_axis.push_back(n2);
  tilen2->from_axis = {n2};

  basen2->name = "base_n2";
  basen2->axis_pos = AxisPosition::INNER;
  basen2->bind_multicore = false;
  basen2->is_last = true;
  basen2->is_node_innerest_dim = true;
  basen2->size = sym_basen2;
  basen2->orig_axis.push_back(n2);
  basen2->from_axis = {tilen2};
  model_info.arg_list.emplace_back(n2);
  model_info.arg_list.emplace_back(tilen2);
  model_info.arg_list.emplace_back(basen2);

  Expr btbuf_occupy = Max((CreateExpr(4) * expr_basen1), (CreateExpr(4) * expr_basen2));
  Expr l0c_occupy = Max((CreateExpr(4) * expr_basen1 * expr_basem1), (CreateExpr(4) * expr_basen2 * expr_basem2));
  Expr ub_occupy = (CreateExpr(10) * expr_basen1 * expr_ubm);
  Expr core_num = Max((Ceiling(expr_n2 / expr_tilen2) * Ceiling(expr_maxTokens / expr_tilem2)), (Ceiling(expr_n1 / expr_tilen1) * Ceiling(expr_maxTokens / expr_tilem1)));
  std::map<HardwareDef, Expr> hardware_cons;
  model_info.hardware_cons[HardwareDef::BTBUF] = btbuf_occupy;
  model_info.hardware_cons[HardwareDef::L0C] = l0c_occupy;
  model_info.hardware_cons[HardwareDef::UB] = ub_occupy;
  model_info.hardware_cons[HardwareDef::CORENUM] = core_num;
  
  Expr m1_cnt = (expr_tilem1 / expr_basem1);
  Expr ubm1_cnt = (expr_basem1 / expr_ubm);
  Expr m2_cnt = (expr_tilem2 / expr_basem2);
  Expr n1_cnt = (expr_tilen1 / expr_basen1);
  Expr n2_cnt = (expr_tilen2 / expr_basen2);

  Expr ubm_mte2 = (((expr_ubm * expr_basen1) * CreateExpr(2)) / CreateExpr(32));
  Expr v_mte2 = (m1_cnt * ubm1_cnt * n1_cnt) * ubm_mte2;
  std::cout << "v_mte2: " << v_mte2->Str() << std::endl;
  
  Expr ubm_vector = (((expr_ubm * expr_basen1) * CreateExpr(2)) / CreateExpr(128));
  Expr vector = (m1_cnt * ubm1_cnt * n1_cnt) * ubm_vector;
  std::cout << "vector: " << vector->Str() << std::endl;

  Expr ubm_mte3 = (((expr_ubm * expr_basen1) * CreateExpr(2)) / CreateExpr(64));
  Expr v_mte3 = (m1_cnt * ubm1_cnt * n1_cnt) * ubm_mte3;
  std::cout << "v_mte3: " << v_mte3->Str() << std::endl;
  
  Expr m1_mte2 = (expr_basem1 * expr_k1) / (CreateExpr(32) / Max(CreateExpr(1), (CreateExpr(256) / expr_k1)));
  Expr n1_mte2 = (expr_k1 * expr_basen1) / (CreateExpr(32) / Max(CreateExpr(1), (CreateExpr(256) / expr_basen1)));
  Expr first_mte2 = m1_mte2 + n1_mte2;
  Expr m2_mte2 = (expr_basem2 * expr_n1) / (CreateExpr(32) / Max(CreateExpr(1), (CreateExpr(256) / expr_n1)));
  Expr n2_mte2 = (expr_n1 * expr_basen2) / (CreateExpr(32) / Max(CreateExpr(1), (CreateExpr(256) / expr_basen2)));
  Expr second_mte2 = m2_mte2 + n2_mte2;
  Expr mte2 = (m1_cnt * n1_cnt) * first_mte2 + (m2_cnt * n2_cnt) * second_mte2;
  std::cout << "mte2: " << mte2->Str() << std::endl;
  
  Expr first_cube = Ceiling(expr_basem1 / CreateExpr(16)) * Ceiling(expr_k1 / CreateExpr(16)) * Ceiling(expr_basen1 / CreateExpr(16));
  Expr second_cube = Ceiling(expr_basem2 / CreateExpr(16)) * Ceiling(expr_n1 / CreateExpr(16)) * Ceiling(expr_basen2 / CreateExpr(16));
  Expr cube = (m1_cnt * n1_cnt) * first_cube + (m2_cnt * n2_cnt) * second_cube;
  std::cout << "cube: " << cube->Str() << std::endl;

  model_info.objects[PipeType::AIV_MTE2] = v_mte2;
  model_info.objects[PipeType::AIV_VEC] = vector;
  model_info.objects[PipeType::AIV_MTE3] = v_mte3;
  model_info.objects[PipeType::AIC_MTE2] = mte2;
  model_info.objects[PipeType::AIC_MAC] = cube;
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[g_father_to_child_no_tail].push_back(std::pair(expr_basem1, expr_ubm));
  model_info.output_size = 1;

  return model_info;
}
}  // namespace att
