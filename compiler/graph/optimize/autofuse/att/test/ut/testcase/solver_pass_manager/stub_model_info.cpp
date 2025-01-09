#include "solver_pass_manager/stub_model_info.h"
namespace att {
ModelInfo CreateModelInfo(const uint32_t m_align)
{
  ModelInfo model_info;
  // set m
  Expr expr_m = CreateExpr("m_size");
  Expr expr_tilem = CreateExpr("tilem_size");
  Expr expr_stepm = CreateExpr("stepm_size");
  Expr expr_basem = CreateExpr("basem_size");
  SymVarInfoPtr sym_m = std::make_shared<SymVarInfo>(expr_m);
  SymVarInfoPtr sym_tilem = std::make_shared<SymVarInfo>(expr_tilem);
  sym_tilem->align = 16;
  sym_tilem->related_scope = {HardwareDef::L2};
  SymVarInfoPtr sym_stepm = std::make_shared<SymVarInfo>(expr_stepm);
  sym_stepm->align = 16;
  sym_stepm->related_scope = {HardwareDef::L1, HardwareDef::CORENUM};
  SymVarInfoPtr sym_basem = std::make_shared<SymVarInfo>(expr_basem);
  sym_basem->align = 16;
  sym_basem->related_scope = {HardwareDef::L0A, HardwareDef::L0C};
  AttAxisPtr m = std::make_shared<AttAxis>();
  AttAxisPtr tilem = std::make_shared<AttAxis>();
  AttAxisPtr stepm = std::make_shared<AttAxis>();
  AttAxisPtr basem = std::make_shared<AttAxis>();
  m->name = "m";
  m->axis_pos = AxisPosition::ORIGIN;
  m->bind_multicore = false;
  m->is_last = false;
  m->is_node_innerest_dim = false;
  m->axis_continuous_map[0] = {0, -2};
  m->axis_continuous_map[1] = {0, -2};
  m->axis_continuous_map[2] = {INT64_MAX};
  sym_m->value_range.first = 1;
  sym_m->value_range.second = 10000;
  sym_m->align = m_align;
  m->size = sym_m;
  std::map<uint32_t, std::vector<int64_t>> map_info;
  map_info[0] = {1, 2};
  map_info[1] = {INT64_MAX};
  map_info[2] = {3};
  map_info[3] = {4};
  m->axis_continuous_map = map_info;
  
  tilem->name = "tilem";
  tilem->axis_pos = AxisPosition::INNER;
  tilem->bind_multicore = false;
  tilem->is_last = false;
  tilem->is_node_innerest_dim = true;
  tilem->size = sym_tilem;
  tilem->orig_axis.push_back(m.get());
  tilem->from_axis = {m.get()};

  stepm->name = "stepm";
  stepm->axis_pos = AxisPosition::INNER;
  stepm->bind_multicore = true;
  stepm->is_last = false;
  stepm->is_node_innerest_dim = true;
  stepm->size = sym_stepm;
  stepm->orig_axis.push_back(m.get());
  stepm->from_axis = {tilem.get()};

  basem->name = "basem";
  basem->axis_pos = AxisPosition::INNER;
  basem->bind_multicore = false;
  basem->is_last = true;
  basem->is_node_innerest_dim = true;
  basem->size = sym_basem;
  basem->orig_axis.push_back(m.get());
  basem->from_axis = {stepm.get()};
  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(stepm);
  model_info.arg_list.emplace_back(basem);
  Optional test_optional;
  test_optional.optional_name = "test";
  test_optional.data_type = "int32_t";
  test_optional.min_value = "1";
  test_optional.max_value = "100";
  model_info.graph_input_infos.optional_atts[1U] = test_optional;
  InputTensor input_tensor;
  input_tensor.data_type = 1;
  input_tensor.format = 2;
  model_info.graph_input_infos.input_atts[1U] = input_tensor;

  // set n
  Expr expr_n = CreateExpr("n_size");
  Expr expr_tilen = CreateExpr("tilen_size");
  Expr expr_stepn = CreateExpr("stepn_size");
  Expr expr_basen = CreateExpr("basen_size");
  SymVarInfoPtr sym_n = std::make_shared<SymVarInfo>(expr_n);
  SymVarInfoPtr sym_tilen = std::make_shared<SymVarInfo>(expr_tilen);
  sym_tilen->align = 16;
  sym_tilen->related_scope = {HardwareDef::L2};
  SymVarInfoPtr sym_stepn = std::make_shared<SymVarInfo>(expr_stepn);
  sym_stepn->align = 128;
  sym_stepn->related_scope = {HardwareDef::L1, HardwareDef::CORENUM};
  SymVarInfoPtr sym_basen = std::make_shared<SymVarInfo>(expr_basen);
  sym_basen->align = 16;
  sym_basen->related_scope = {HardwareDef::L0B, HardwareDef::L0C};
  AttAxisPtr n = std::make_shared<AttAxis>();
  AttAxisPtr tilen = std::make_shared<AttAxis>();
  AttAxisPtr stepn = std::make_shared<AttAxis>();
  AttAxisPtr basen = std::make_shared<AttAxis>();
  n->name = "n";
  n->axis_pos = AxisPosition::ORIGIN;
  n->bind_multicore = false;
  n->is_last = false;
  n->is_node_innerest_dim = false;
  n->size = sym_n;
  n->axis_continuous_map[0] = {-1};
  n->axis_continuous_map[1] = {-1};
  n->axis_continuous_map[2] = {INT64_MAX};
  
  tilen->name = "tilen";
  tilen->axis_pos = AxisPosition::INNER;
  tilen->bind_multicore = false;
  tilen->is_last = false;
  tilen->is_node_innerest_dim = true;
  tilen->size = sym_tilen;
  tilen->orig_axis.push_back(n.get());
  tilen->from_axis = {n.get()};

  stepn->name = "stepn";
  stepn->axis_pos = AxisPosition::INNER;
  stepn->bind_multicore = true;
  stepn->is_last = false;
  stepn->is_node_innerest_dim = true;
  stepn->size = sym_stepn;
  stepn->orig_axis.push_back(n.get());
  stepn->from_axis = {tilen.get()};

  basen->name = "basen";
  basen->axis_pos = AxisPosition::INNER;
  basen->bind_multicore = false;
  basen->is_last = true;
  basen->is_node_innerest_dim = true;
  basen->size = sym_basen;
  basen->orig_axis.push_back(n.get());
  basen->from_axis = {stepn.get()};


  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(stepn);
  model_info.arg_list.emplace_back(basen);

  // setk
  Expr expr_k = CreateExpr("k_size");
  SymConstInfoPtr sym_k = std::make_shared<SymConstInfo>(expr_k);
  sym_k->const_value = 128u;
  AttAxisPtr k = std::make_shared<AttAxis>();
  k->name = "k";
  k->axis_pos = AxisPosition::ORIGIN;
  k->bind_multicore = false;
  k->is_last = false;
  k->is_node_innerest_dim = false;
  k->size = sym_k;
  model_info.arg_list.emplace_back(k);


  Expr l0a_occupy =  Mul(Mul(Mul(expr_basem, expr_k), CreateExpr(2)), CreateExpr(2));
  Expr l0b_occupy =  Mul(Mul(Mul(expr_k, expr_basen), CreateExpr(2)), CreateExpr(2));
  Expr l0c_occupy =  Mul(Mul(expr_basem, expr_basen), CreateExpr(4));
  Expr l1_occupy =  Add(Mul(Mul(expr_k, expr_stepm), CreateExpr(4)), Mul(Mul(expr_k, expr_stepn), CreateExpr(4)));
  Expr l2_occupy =  Add(Mul(Mul(expr_tilen, expr_tilem), CreateExpr(2)), Mul(Mul(Add(expr_tilen, expr_tilem), expr_k), CreateExpr(2)));
  Expr core_num = Mul(Div(expr_tilem, expr_stepm), Div(expr_tilen, expr_stepn));
  std::map<HardwareDef, Expr> hardware_cons;
  model_info.hardware_cons[HardwareDef::L0A] = l0a_occupy;
  model_info.hardware_cons[HardwareDef::L0B] = l0b_occupy;
  model_info.hardware_cons[HardwareDef::L0C] = l0c_occupy;
  model_info.hardware_cons[HardwareDef::L1] = l1_occupy;
  model_info.hardware_cons[HardwareDef::L2] = l2_occupy;
  model_info.hardware_cons[HardwareDef::CORENUM] = core_num;
  
  Expr mac = Div(Mul(Mul(expr_basem, expr_basen),expr_k), Mul(CreateExpr(16), CreateExpr(256)));
  Expr mte = Add(Div(Mul(expr_stepm, expr_k), CreateExpr(32)), Div(Mul(expr_stepn, expr_k), CreateExpr(32)));
  model_info.objects[PipeType::AIC_MAC] = mac;
  model_info.objects[PipeType::AIC_MTE2] = mte;
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[g_father_to_child_no_tail].push_back(std::pair(expr_stepm, expr_basem));
  model_info.eq_exprs[g_father_to_child_no_tail].push_back(std::pair(expr_stepn, expr_basen));
  model_info.leq_exprs[g_father_to_child_larger].push_back(Sub(expr_tilem, expr_stepm));
  model_info.leq_exprs[g_father_to_child_larger].push_back(Sub(expr_tilen, expr_stepn));
  model_info.container_exprs["Q1"] = Add(expr_m, expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = Add(expr_m, expr_n);
  model_info.output_size = 1;
  return model_info;
}
}  // namespace att
