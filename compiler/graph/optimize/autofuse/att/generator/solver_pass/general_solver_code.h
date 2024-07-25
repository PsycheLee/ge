/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 * 
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 * http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#ifndef ATT_GENERAL_SOLVER_H_
#define ATT_GENERAL_SOLVER_H_
#include <string>

namespace att {
static std::string GetGeneralSolver() {
  std::string general_solver = "";
  general_solver += "#include <iostream>\n";
  general_solver += "#include <cstdint>\n";
  general_solver += "\n";
  general_solver += "enum class Locality\n";
  general_solver += "{\n";
  general_solver += "    GLOBALVALID,\n";
  general_solver += "    LOCALVALID,\n";
  general_solver += "    CROSSREGION,\n";
  general_solver += "    INVALID,\n";
  general_solver += "    ALTERNATIVE,\n";
  general_solver += "    REJECT,\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "enum class TunePriority\n";
  general_solver += "{\n";
  general_solver += "    HARMLESS,\n";
  general_solver += "    DILATED,\n";
  general_solver += "    NORMAL,\n";
  general_solver += "    OTHER,\n";
  general_solver += "    TABU,\n";
  general_solver += "    REFUSE,\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "enum class FuncInfo\n";
  general_solver += "{\n";
  general_solver += "    LEQ,\n";
  general_solver += "    BUFFER,\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "enum class UpdateDirection\n";
  general_solver += "{\n";
  general_solver += "    POSITIVE,\n";
  general_solver += "    NONE,\n";
  general_solver += "    NEGATIVE,\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct UpdateInfo\n";
  general_solver += "{\n";
  general_solver += "    int32_t idx{0};\n";
  general_solver += "    uint32_t thres{0};\n";
  general_solver +=
      "    UpdateDirection update_direction{UpdateDirection::NONE};\n";
  general_solver += "    double init_obj{0};\n";
  general_solver += "    double init_cons{0};\n";
  general_solver +=
      "    UpdateInfo(int32_t idx, uint32_t thres, UpdateDirection direction, "
      "double obj = 0, double cons = 0) : idx(idx), thres(thres), "
      "update_direction(direction), init_obj(obj), init_cons(cons) {}\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct Node\n";
  general_solver += "{\n";
  general_solver += "    uint32_t value{0};\n";
  general_solver += "    bool searched{false};\n";
  general_solver += "    Node *next_val{nullptr};\n";
  general_solver += "    Node *next_var{nullptr};\n";
  general_solver += "    Node *next_node{nullptr};\n";
  general_solver += "    explicit Node(uint32_t val) : value(val) {}\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "class VisitedNode\n";
  general_solver += "{\n";
  general_solver += "public:\n";
  general_solver += "    explicit VisitedNode(int32_t var_num) : depth(var_num)\n";
  general_solver += "    {\n";
  general_solver += "        head = new Node(0);\n";
  general_solver += "        tail = head;\n";
  general_solver += "    }\n";
  general_solver += "    ~VisitedNode()\n";
  general_solver += "    {\n";
  general_solver += "        Node *temp;\n";
  general_solver += "        Node *cur = head;\n";
  general_solver += "        while (cur != nullptr)\n";
  general_solver += "        {\n";
  general_solver += "            temp = cur;\n";
  general_solver += "            cur = cur->next_node;\n";
  general_solver += "            delete temp;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    Node *GetVarVal(uint32_t *vars);\n";
  general_solver += "\n";
  general_solver += "private:\n";
  general_solver += "    int32_t depth{0};\n";
  general_solver += "    Node *head{nullptr};\n";
  general_solver += "    Node *tail{nullptr};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct SolverInput\n";
  general_solver += "{\n";
  general_solver += "    int32_t var_num{0};\n";
  general_solver += "    int32_t leq_num{0};\n";
  general_solver += "    uint32_t *upper_bound{nullptr};\n";
  general_solver += "    uint32_t *cur_vars{nullptr};\n";
  general_solver += "    bool *update_last{nullptr};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct SolverConfig\n";
  general_solver += "{\n";
  general_solver += "    int32_t top_num{5};\n";
  general_solver += "    int32_t search_length{1};\n";
  general_solver += "    int32_t iterations{500};\n";
  general_solver += "    bool simple_ver{false};\n";
  general_solver += "    bool get_log{true};\n";
  general_solver += "    double momentum_factor{0.9};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "class VarVal\n";
  general_solver += "{\n";
  general_solver += "public:\n";
  general_solver += "    ~VarVal()\n";
  general_solver += "    {\n";
  general_solver += "        delete[] vars_;\n";
  general_solver += "    }\n";
  general_solver += "    void GetVarInfo(double &obj, double &cons) const;\n";
  general_solver += "    void GetVars(uint32_t *vars);\n";
  general_solver += "    bool SetVarVal(int32_t var_num, double obj, double cons, "
                    "uint32_t *varval);\n";
  general_solver += "\n";
  general_solver += "private:\n";
  general_solver += "    int32_t var_num_{0};\n";
  general_solver += "    double obj_{0};\n";
  general_solver += "    double cons_{0};\n";
  general_solver += "    uint32_t *vars_{nullptr};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "class Result\n";
  general_solver += "{\n";
  general_solver += "public:\n";
  general_solver += "    ~Result()\n";
  general_solver += "    {\n";
  general_solver += "        for (int32_t i = 0; i < solution_num_; i++)\n";
  general_solver += "        {\n";
  general_solver += "            delete solution_[i];\n";
  general_solver += "        }\n";
  general_solver += "        delete[] solution_;\n";
  general_solver += "    }\n";
  general_solver += "    bool SetResult(int32_t top_num, int32_t var_num);\n";
  general_solver +=
      "    bool AddVarVal(uint32_t *vars, double obj, double cons);\n";
  general_solver +=
      "    bool GetResult(int32_t &solution_num, uint32_t *solution);\n";
  general_solver += "\n";
  general_solver += "private:\n";
  general_solver += "    int32_t top_n_{0};\n";
  general_solver += "    int32_t var_num_{0};\n";
  general_solver += "    int32_t solution_num_{0};\n";
  general_solver += "    VarVal **solution_{nullptr};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct VarInfo\n";
  general_solver += "{\n";
  general_solver += "    int32_t var_num{0};\n";
  general_solver += "    int32_t chosen_var_idx{-1};\n";
  general_solver += "    uint32_t *upper_bound{nullptr};\n";
  general_solver += "    uint32_t *history_vars{nullptr};\n";
  general_solver += "    uint32_t *rec_vars{nullptr};\n";
  general_solver += "    uint32_t *cur_vars{nullptr};\n";
  general_solver += "    uint32_t *target_val{nullptr};\n";
  general_solver += "    bool *update_last{nullptr};\n";
  general_solver += "    ~VarInfo()\n";
  general_solver += "    {\n";
  general_solver += "        delete[] upper_bound;\n";
  general_solver += "        delete[] history_vars;\n";
  general_solver += "        delete[] rec_vars;\n";
  general_solver += "        delete[] cur_vars;\n";
  general_solver += "        delete[] target_val;\n";
  general_solver += "        delete[] update_last;\n";
  general_solver += "    }\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct ConsInfo\n";
  general_solver += "{\n";
  general_solver += "    int32_t leq_num{0};\n";
  general_solver += "    double *leqs{nullptr};\n";
  general_solver += "    ~ConsInfo()\n";
  general_solver += "    {\n";
  general_solver += "        delete[] leqs;\n";
  general_solver += "    }\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "struct Momentum\n";
  general_solver += "{\n";
  general_solver += "    double *momentum{nullptr};\n";
  general_solver += "    double *cur_value{nullptr};\n";
  general_solver += "    bool *is_valid{nullptr};\n";
  general_solver += "    ~Momentum()\n";
  general_solver += "    {\n";
  general_solver += "        delete[] momentum;\n";
  general_solver += "        delete[] cur_value;\n";
  general_solver += "        delete[] is_valid;\n";
  general_solver += "    }\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "class general_solver\n";
  general_solver += "{\n";
  general_solver += "public:\n";
  general_solver += "    explicit general_solver(const SolverConfig &config)\n";
  general_solver += "    {\n";
  general_solver += "        solver_config_ = config;\n";
  general_solver += "    }\n";
  general_solver += "    ~general_solver()\n";
  general_solver += "    {\n";
  general_solver += "        delete var_info_;\n";
  general_solver += "        delete cons_info_;\n";
  general_solver += "        delete momentum_info_;\n";
  general_solver += "        delete visited_node_;\n";
  general_solver += "        delete result_;\n";
  general_solver += "    }\n";
  general_solver += "\n";
  general_solver += "    bool Init(const SolverInput &input);\n";
  general_solver += "    bool Run(int32_t &solution_num, uint32_t *solutions);\n";
  general_solver += "\n";
  general_solver += "    int32_t GetVarNum() const;\n";
  general_solver += "    bool SetCurVars(uint32_t *vars);\n";
  general_solver += "    bool SetUpperBound(uint32_t *upper_bound);\n";
  general_solver += "\n";
  general_solver += "    void PrintCurVars(int32_t iter);\n";
  general_solver += "\n";
  general_solver +=
      "    double GetFuncVal(uint32_t *vars, FuncInfo func_info);\n";
  general_solver += "    UpdateDirection GetDescent(uint32_t *vars, int32_t idx, "
                    "FuncInfo func_info);\n";
  general_solver += "\n";
  general_solver += "    virtual void MapVarVal(uint32_t *vars) = 0;\n";
  general_solver += "    virtual double GetObj(uint32_t *vars) = 0;\n";
  general_solver += "    virtual double GetBuffCost(uint32_t *vars) = 0;\n";
  general_solver += "    virtual double GetLeqCost(uint32_t *vars) = 0;\n";
  general_solver +=
      "    virtual bool CheckLocalValid(double *leqs, int32_t idx) = 0;\n";
  general_solver += "    virtual void UpdateLeqs(uint32_t *vars, int32_t idx, "
                    "double *leqs) = 0;\n";
  general_solver += "\n";
  general_solver += "private:\n";
  general_solver += "    bool SetVarInfo(const SolverInput &input);\n";
  general_solver += "    bool SetConsInfo(int32_t leq_num);\n";
  general_solver += "    bool SetMomentum(int32_t var_num);\n";
  general_solver += "    bool SetResult(int32_t top_num, int32_t var_num);\n";
  general_solver += "\n";
  general_solver += "    bool SetSolverInput(const SolverInput &input);\n";
  general_solver += "    bool SearchVars(uint32_t *vars) const;\n";
  general_solver += "    bool UpdateCurVarVal(uint32_t value, int32_t idx);\n";
  general_solver += "\n";
  general_solver +=
      "    Locality GetLocality(int32_t idx, UpdateDirection update_direction);\n";
  general_solver += "    bool GetCoarseLoc(const UpdateInfo *update_info, "
                    "uint32_t &step, Locality &cur_locality);\n";
  general_solver += "    bool GetFineLoc(const UpdateInfo *update_info, "
                    "uint32_t &step, Locality &cur_locality);\n";
  general_solver += "    bool GetPeerLoc(const UpdateInfo *update_info, "
                    "Locality &cur_locality);\n";
  general_solver +=
      "    bool LocateLoc(const UpdateInfo *update_info, uint32_t &step, "
      "Locality &cur_locality, Locality &best_locality);\n";
  general_solver += "    bool TryLocate(int32_t idx, double init_obj, Locality "
                    "&best_locality);\n";
  general_solver += "\n";
  general_solver += "    TunePriority GetTunePriority(int32_t idx, double rec_obj, "
                    "double &cur_obj);\n";
  general_solver +=
      "    bool SearchLoc(const UpdateInfo *update_info, uint32_t &step, "
      "double &cur_obj, TunePriority &cur_priority);\n";
  general_solver += "    bool GetHarmlessLoc(const UpdateInfo *update_info, "
                    "uint32_t &step, double &cur_obj);\n";
  general_solver += "    bool GetDilatedLoc(const UpdateInfo *update_info, "
                    "uint32_t &step);\n";
  general_solver += "    bool TuneLoc(const UpdateInfo *update_info, double "
                    "cur_obj, uint32_t &step, TunePriority &cur_priority, "
                    "TunePriority &best_priority);\n";
  general_solver +=
      "    bool TryTune(int32_t idx, UpdateDirection update_direction, double "
      "init_obj, double init_cons, TunePriority &best_priority);\n";
  general_solver += "\n";
  general_solver += "    bool CheckValid() const;\n";
  general_solver += "    void ResetMomentum();\n";
  general_solver += "    void UpdateMomentum(int32_t idx, double update_value, "
                    "Locality cur_locality, Locality &best_locality);\n";
  general_solver +=
      "    void UpdateMomentum(int32_t idx, double update_value, TunePriority "
      "cur_priority, TunePriority &best_priority);\n";
  general_solver += "    bool GetBestChoice();\n";
  general_solver += "    bool UpdateBestVar();\n";
  general_solver += "\n";
  general_solver += "    void Initialize(int32_t iter);\n";
  general_solver += "    bool LocateRegion();\n";
  general_solver += "    bool FineTune();\n";
  general_solver += "    bool RecordBestVarVal(double obj);\n";
  general_solver += "    bool is_feasible_;\n";
  general_solver += "    bool has_feasible_;\n";
  general_solver += "\n";
  general_solver += "    SolverConfig solver_config_;\n";
  general_solver += "    Result *result_{nullptr};\n";
  general_solver += "    VarInfo *var_info_{nullptr};\n";
  general_solver += "    ConsInfo *cons_info_{nullptr};\n";
  general_solver += "    Momentum *momentum_info_{nullptr};\n";
  general_solver += "    VisitedNode *visited_node_{nullptr};\n";
  general_solver += "};\n";
  general_solver += "\n";
  general_solver += "inline int32_t SMAX(int32_t a, int32_t b)\n";
  general_solver += "{\n";
  general_solver += "    return (a > b) ? a : b;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "inline int32_t SMIN(int32_t a, int32_t b)\n";
  general_solver += "{\n";
  general_solver += "    return (a < b) ? a : b;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "inline bool IsEqual(double a, double b)\n";
  general_solver += "{\n";
  general_solver += "    const double epsilon = 0.001;\n";
  general_solver += "    double abs = (a > b) ? (a - b) : (b - a);\n";
  general_solver += "    return abs < epsilon;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "inline int32_t GetValue(UpdateDirection update_direction)\n";
  general_solver += "{\n";
  general_solver += "    const int32_t positive = 1;\n";
  general_solver += "    const int32_t none = 0;\n";
  general_solver += "    const int32_t negative = -1;\n";
  general_solver +=
      "    return (update_direction == UpdateDirection::POSITIVE) ? positive : "
      "(update_direction == UpdateDirection::NEGATIVE ? negative : none);\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "inline uint32_t Bound(uint32_t upper_bound, uint32_t lower_bound, "
      "uint32_t val, uint32_t step, UpdateDirection direction)\n";
  general_solver += "{\n";
  general_solver += "    if (direction == UpdateDirection::POSITIVE)\n";
  general_solver += "    {\n";
  general_solver += "        return (step + val > upper_bound) ? upper_bound : "
                    "(step + val);\n";
  general_solver += "    }\n";
  general_solver += "    return (step > val) ? lower_bound : ((val - step < "
                    "lower_bound) ? lower_bound : (val - step));\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "void VarVal::GetVarInfo(double &obj, double &cons) const\n";
  general_solver += "{\n";
  general_solver += "    obj = obj_;\n";
  general_solver += "    cons = cons_;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "void VarVal::GetVars(uint32_t *vars)\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < var_num_; i++)\n";
  general_solver += "    {\n";
  general_solver += "        vars[i] = vars_[i];\n";
  general_solver += "    }\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool VarVal::SetVarVal(int32_t var_num, double obj, "
                    "double cons, uint32_t *varval)\n";
  general_solver += "{\n";
  general_solver += "    if (var_num > 0)\n";
  general_solver += "    {\n";
  general_solver += "        var_num_ = var_num;\n";
  general_solver += "        obj_ = obj;\n";
  general_solver += "        cons_ = cons;\n";
  general_solver += "        vars_ = new uint32_t[var_num];\n";
  general_solver += "        for (int32_t i = 0; i < var_num; i++)\n";
  general_solver += "        {\n";
  general_solver += "            vars_[i] = varval[i];\n";
  general_solver += "        }\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "// 是否需要增强局部搜索的质量\n";
  general_solver += "Node *VisitedNode::GetVarVal(uint32_t *vars)\n";
  general_solver += "{\n";
  general_solver += "    Node *cur = head;\n";
  general_solver += "    Node *new_node;\n";
  general_solver += "    for (int32_t i = 0; i < depth; i++)\n";
  general_solver += "    {\n";
  general_solver += "        if (!cur->next_var)\n";
  general_solver += "        {\n";
  general_solver += "            new_node = new Node(vars[i]);\n";
  general_solver += "            cur->next_var = new_node;\n";
  general_solver += "            tail->next_node = new_node;\n";
  general_solver += "            tail = tail->next_node;\n";
  general_solver += "        }\n";
  general_solver += "        cur = cur->next_var;\n";
  general_solver += "        while (cur->next_val != nullptr)\n";
  general_solver += "        {\n";
  general_solver += "            if (cur->value == vars[i])\n";
  general_solver += "            {\n";
  general_solver += "                break;\n";
  general_solver += "            }\n";
  general_solver += "            cur = cur->next_val;\n";
  general_solver += "        }\n";
  general_solver += "        if (cur->value != vars[i])\n";
  general_solver += "        {\n";
  general_solver += "            new_node = new Node(vars[i]);\n";
  general_solver += "            cur->next_val = new_node;\n";
  general_solver += "            tail->next_node = new_node;\n";
  general_solver += "            tail = tail->next_node;\n";
  general_solver += "            cur = new_node;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    return cur;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool Result::SetResult(int32_t top_num, int32_t var_num)\n";
  general_solver += "{\n";
  general_solver += "    if (top_num > 0)\n";
  general_solver += "    {\n";
  general_solver += "        solution_num_ = 0;\n";
  general_solver += "        top_n_ = top_num;\n";
  general_solver += "        var_num_ = var_num;\n";
  general_solver += "        solution_ = new VarVal *[top_num];\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool Result::AddVarVal(uint32_t *vars, double obj, double cons)\n";
  general_solver += "{\n";
  general_solver += "    int32_t rec_num = solution_num_;\n";
  general_solver += "    VarVal *new_vars = new VarVal();\n";
  general_solver += "    VarVal **temp = new VarVal *[rec_num];\n";
  general_solver += "\n";
  general_solver += "    solution_num_ = SMIN(solution_num_ + 1, top_n_);\n";
  general_solver += "\n";
  general_solver += "    for (int32_t i = 0; i < rec_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        temp[i] = solution_[i];\n";
  general_solver += "    }\n";
  general_solver += "\n";
  general_solver +=
      "    if (!new_vars->SetVarVal(var_num_, obj, cons, vars))\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "\n";
  general_solver += "    int32_t cnt_num = 0;\n";
  general_solver += "    int32_t temp_idx = 0;\n";
  general_solver += "    double cur_obj;\n";
  general_solver += "    double cur_cons;\n";
  general_solver += "    bool has_add = false;\n";
  general_solver += "\n";
  general_solver += "    /*\n";
  general_solver += "     temp: 最大容量为top_n的备选可行解集\n";
  general_solver += "     先将solution_复制到temp中\n";
  general_solver += "     然后比较new_vars的目标值与temp中元素的目标值\n";
  general_solver += "     自小到大地将可行解填入solution_\n";
  general_solver += "    */\n";
  general_solver +=
      "    while (cnt_num < solution_num_ && temp_idx < rec_num)\n";
  general_solver += "    {\n";
  general_solver += "        temp[temp_idx]->GetVarInfo(cur_obj, cur_cons);\n";
  general_solver += "        if (!has_add && (obj < cur_obj || (IsEqual(obj, "
                    "cur_obj) && cons < cur_cons)))\n";
  general_solver += "        {\n";
  general_solver += "            has_add = true;\n";
  general_solver += "            solution_[cnt_num++] = new_vars;\n";
  general_solver += "        }\n";
  general_solver += "        else\n";
  general_solver += "        {\n";
  general_solver += "            solution_[cnt_num++] = temp[temp_idx++];\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "\n";
  general_solver += "    if (!has_add && cnt_num < solution_num_)\n";
  general_solver += "    {\n";
  general_solver += "        solution_[cnt_num++] = new_vars;\n";
  general_solver += "    }\n";
  general_solver += "\n";
  general_solver += "    for (int32_t i = 0; i < rec_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        temp[i] = nullptr;\n";
  general_solver += "    }\n";
  general_solver += "    delete[] temp;\n";
  general_solver += "\n";
  general_solver += "    return cnt_num == solution_num_;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool Result::GetResult(int32_t &solution_num, uint32_t *solution)\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < solution_num_; i++)\n";
  general_solver += "    {\n";
  general_solver += "        solution_[i]->GetVars(solution + i * var_num_);\n";
  general_solver += "    }\n";
  general_solver += "    solution_num = solution_num_;\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "double general_solver::GetFuncVal(uint32_t *vars, FuncInfo func_info)\n";
  general_solver += "{\n";
  general_solver += "    if (func_info == FuncInfo::BUFFER)\n";
  general_solver += "    {\n";
  general_solver += "        return GetBuffCost(vars);\n";
  general_solver += "    }\n";
  general_solver += "    else if (func_info == FuncInfo::LEQ)\n";
  general_solver += "    {\n";
  general_solver += "        return GetLeqCost(vars);\n";
  general_solver += "    }\n";
  general_solver += "    return 0;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "UpdateDirection general_solver::GetDescent(uint32_t "
                    "*vars, int32_t idx, FuncInfo func_info)\n";
  general_solver += "{\n";
  general_solver += "    uint32_t rec = vars[idx];\n";
  general_solver += "    double cur_val = GetFuncVal(vars, func_info);\n";
  general_solver += "    if (vars[idx] + 1 <= var_info_->upper_bound[idx])\n";
  general_solver += "    {\n";
  general_solver += "        vars[idx] += 1;\n";
  general_solver += "        double next_val = GetFuncVal(vars, func_info);\n";
  general_solver += "        vars[idx] -= 1;\n";
  general_solver += "        if (!IsEqual(cur_val, next_val))\n";
  general_solver += "        {\n";
  general_solver += "            return (cur_val > next_val) ? "
                    "UpdateDirection::POSITIVE : UpdateDirection::NEGATIVE;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    if (vars[idx] - 1 >= 1)\n";
  general_solver += "    {\n";
  general_solver += "        vars[idx] -= 1;\n";
  general_solver += "        double pre_val = GetFuncVal(vars, func_info);\n";
  general_solver += "        vars[idx] += 1;\n";
  general_solver += "        if (!IsEqual(cur_val, pre_val))\n";
  general_solver += "        {\n";
  general_solver += "            return (pre_val > cur_val) ? "
                    "UpdateDirection::POSITIVE : UpdateDirection::NEGATIVE;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    return UpdateDirection::NONE;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::SetVarInfo(const SolverInput &input)\n";
  general_solver += "{\n";
  general_solver += "    if (input.var_num > 0)\n";
  general_solver += "    {\n";
  general_solver += "        var_info_ = new VarInfo();\n";
  general_solver += "        var_info_->var_num = input.var_num;\n";
  general_solver +=
      "        var_info_->upper_bound = new uint32_t[input.var_num];\n";
  general_solver +=
      "        var_info_->history_vars = new uint32_t[input.var_num];\n";
  general_solver +=
      "        var_info_->rec_vars = new uint32_t[input.var_num];\n";
  general_solver +=
      "        var_info_->cur_vars = new uint32_t[input.var_num];\n";
  general_solver +=
      "        var_info_->target_val = new uint32_t[input.var_num];\n";
  general_solver +=
      "        var_info_->update_last = new bool[input.var_num];\n";
  general_solver += "        SetCurVars(input.cur_vars);\n";
  general_solver += "        SetUpperBound(input.upper_bound);\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::SetConsInfo(int32_t leq_num)\n";
  general_solver += "{\n";
  general_solver += "    if (leq_num > 0)\n";
  general_solver += "    {\n";
  general_solver += "        cons_info_ = new ConsInfo();\n";
  general_solver += "        cons_info_->leq_num = leq_num;\n";
  general_solver += "        cons_info_->leqs = new double[leq_num];\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::SetMomentum(int32_t var_num)\n";
  general_solver += "{\n";
  general_solver += "    if (var_num > 0)\n";
  general_solver += "    {\n";
  general_solver += "        momentum_info_ = new Momentum();\n";
  general_solver += "        momentum_info_->momentum = new double[var_num];\n";
  general_solver +=
      "        momentum_info_->cur_value = new double[var_num];\n";
  general_solver += "        momentum_info_->is_valid = new bool[var_num];\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::SetSolverInput(const SolverInput &input)\n";
  general_solver += "{\n";
  general_solver += "    if (input.var_num <= 0)\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "    visited_node_ = new VisitedNode(input.var_num);\n";
  general_solver += "    if (SetVarInfo(input) && SetConsInfo(input.leq_num) "
                    "&& SetMomentum(input.var_num))\n";
  general_solver += "    {\n";
  general_solver +=
      "        for (int32_t i = 0; i < var_info_->var_num; i++)\n";
  general_solver += "        {\n";
  general_solver +=
      "            var_info_->update_last[i] = input.update_last[i];\n";
  general_solver += "        }\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::Init(const SolverInput &input)\n";
  general_solver += "{\n";
  general_solver += "    result_ = new Result();\n";
  general_solver += "    if (!SetSolverInput(input))\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver +=
      "    if (!result_->SetResult(solver_config_.top_num, input.var_num))\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::SetCurVars(uint32_t *vars)\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < var_info_->var_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        if (vars[i] <= 0)\n";
  general_solver += "        {\n";
  general_solver += "            return false;\n";
  general_solver += "        }\n";
  general_solver += "        var_info_->cur_vars[i] = vars[i];\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::SetUpperBound(uint32_t *upper_bound)\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < var_info_->var_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        if (upper_bound[i] <= 0)\n";
  general_solver += "        {\n";
  general_solver += "            return false;\n";
  general_solver += "        }\n";
  general_solver += "        var_info_->upper_bound[i] = upper_bound[i];\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "void general_solver::PrintCurVars(int32_t iter)\n";
  general_solver += "{\n";
  general_solver += "    std::cout << \"iter = \" << iter << std::endl;\n";
  general_solver += "    MapVarVal(var_info_->cur_vars);\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "// 仅用于更新特定变量\n";
  general_solver +=
      "bool general_solver::UpdateCurVarVal(uint32_t value, int32_t idx)\n";
  general_solver += "{\n";
  general_solver += "    if (value <= 0)\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "    var_info_->cur_vars[idx] = value;\n";
  general_solver +=
      "    UpdateLeqs(var_info_->cur_vars, idx, cons_info_->leqs);\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::SearchVars(uint32_t *vars) const\n";
  general_solver += "{\n";
  general_solver += "    Node *cur_node = visited_node_->GetVarVal(vars);\n";
  general_solver += "    return cur_node->searched;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::CheckValid() const\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < cons_info_->leq_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        if (cons_info_->leqs[i] > 0)\n";
  general_solver += "        {\n";
  general_solver += "            return false;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "void general_solver::ResetMomentum()\n";
  general_solver += "{\n";
  general_solver += "    for (int32_t i = 0; i < var_info_->var_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        momentum_info_->is_valid[i] = false;\n";
  general_solver += "    }\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "void general_solver::Initialize(int32_t iter)\n";
  general_solver += "{\n";
  general_solver += "    var_info_->chosen_var_idx = -1;\n";
  general_solver +=
      "    UpdateLeqs(var_info_->cur_vars, -1, cons_info_->leqs);\n";
  general_solver += "    is_feasible_ = CheckValid();\n";
  general_solver += "    has_feasible_ = has_feasible_ || is_feasible_;\n";
  general_solver += "    for (int32_t i = 0; i < var_info_->var_num; i++)\n";
  general_solver += "    {\n";
  general_solver += "        var_info_->history_vars[i] = (iter == 1) ? "
                    "(var_info_->cur_vars[i]) : (var_info_->rec_vars[i]);\n";
  general_solver +=
      "        var_info_->rec_vars[i] = var_info_->cur_vars[i];\n";
  general_solver += "    }\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "Locality general_solver::GetLocality(int32_t idx, "
                    "UpdateDirection update_direction)\n";
  general_solver += "{\n";
  general_solver += "    UpdateDirection cur_direction = "
                    "GetDescent(var_info_->cur_vars, idx, FuncInfo::LEQ);\n";
  general_solver += "    if (CheckValid())\n";
  general_solver += "    {\n";
  general_solver += "        return Locality::GLOBALVALID;\n";
  general_solver += "    }\n";
  general_solver += "    else if (CheckLocalValid(cons_info_->leqs, idx))\n";
  general_solver += "    {\n";
  general_solver += "        return Locality::LOCALVALID;\n";
  general_solver += "    }\n";
  general_solver += "    else if (GetValue(update_direction) * "
                    "GetValue(cur_direction) < 0)\n";
  general_solver += "    {\n";
  general_solver += "        return (var_info_->cur_vars[idx] != "
                    "var_info_->history_vars[idx]) ? Locality::CROSSREGION : "
                    "Locality::REJECT;\n";
  general_solver += "    }\n";
  general_solver += "    return Locality::INVALID;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetCoarseLoc(const UpdateInfo "
                    "*update_info, uint32_t &step, Locality &cur_locality)\n";
  general_solver += "{\n";
  general_solver += "    uint32_t update_value;\n";
  general_solver += "\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    uint32_t thres = update_info->thres;\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver += "    do\n";
  general_solver += "    {\n";
  general_solver += "        step = (step == 0) ? 1 : (step << 1);\n";
  general_solver += "        update_value = Bound(var_info_->upper_bound[idx], "
                    "1, var_info_->rec_vars[idx], step, update_direction);\n";
  general_solver += "        UpdateCurVarVal(update_value, idx);\n";
  general_solver +=
      "        cur_locality = GetLocality(idx, update_direction);\n";
  general_solver +=
      "        var_info_->cur_vars[idx] = var_info_->rec_vars[idx];\n";
  general_solver += "        if (cur_locality <= Locality::CROSSREGION)\n";
  general_solver += "        {\n";
  general_solver +=
      "            step = ((cur_locality == Locality::CROSSREGION) && (step != "
      "1)) ? (step >> 1) : step;\n";
  general_solver += "            break;\n";
  general_solver += "        }\n";
  general_solver += "    } while (step < thres);\n";
  general_solver += "    update_value = Bound(var_info_->upper_bound[idx], 1, "
                    "var_info_->rec_vars[idx], step, update_direction);\n";
  general_solver += "    UpdateCurVarVal(update_value, idx);\n";
  general_solver += "    return thres != 0;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetFineLoc(const UpdateInfo "
                    "*update_info, uint32_t &step, Locality &cur_locality)\n";
  general_solver += "{\n";
  general_solver += "    uint32_t update_value;\n";
  general_solver += "    Locality rec_locality;\n";
  general_solver += "\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver +=
      "    if (GetLocality(idx, update_direction) <= Locality::LOCALVALID)\n";
  general_solver += "    {\n";
  general_solver += "        while (step > 1)\n";
  general_solver += "        {\n";
  general_solver += "            step >>= 1;\n";
  general_solver += "            update_value = var_info_->cur_vars[idx] - "
                    "GetValue(update_direction) * step;\n";
  general_solver += "            UpdateCurVarVal(update_value, idx);\n";
  general_solver +=
      "            rec_locality = GetLocality(idx, update_direction);\n";
  general_solver +=
      "            update_value = var_info_->cur_vars[idx] + ((rec_locality > "
      "Locality::CROSSREGION) ? (GetValue(update_direction) * step) : 0);\n";
  general_solver += "            UpdateCurVarVal(update_value, idx);\n";
  general_solver += "        }\n";
  general_solver +=
      "        cur_locality = GetLocality(idx, update_direction);\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetPeerLoc(const UpdateInfo "
                    "*update_info, Locality &cur_locality)\n";
  general_solver += "{\n";
  general_solver += "    uint32_t left_value;\n";
  general_solver += "    uint32_t right_value;\n";
  general_solver += "    uint32_t mid_value;\n";
  general_solver += "    Locality rec_locality;\n";
  general_solver += "\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    uint32_t rec_value = var_info_->cur_vars[idx];\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver +=
      "    UpdateCurVarVal((update_direction == UpdateDirection::POSITIVE) ? 1 "
      ": var_info_->upper_bound[idx], idx);\n";
  general_solver += "    rec_locality = GetLocality(idx, update_direction);\n";
  general_solver += "    if (rec_locality <= Locality::LOCALVALID)\n";
  general_solver += "    {\n";
  general_solver += "        var_info_->cur_vars[idx] = rec_value;\n";
  general_solver += "    }\n";
  general_solver += "    else\n";
  general_solver += "    {\n";
  general_solver += "        left_value = (update_direction == "
                    "UpdateDirection::POSITIVE) ? (rec_value + 1) : 1;\n";
  general_solver +=
      "        right_value = (update_direction == UpdateDirection::POSITIVE) ? "
      "(var_info_->upper_bound[idx]) : (rec_value - 1);\n";
  general_solver += "        while (left_value < right_value)\n";
  general_solver += "        {\n";
  general_solver +=
      "            mid_value = (left_value + right_value) >> 1;\n";
  general_solver += "            UpdateCurVarVal(mid_value, idx);\n";
  general_solver +=
      "            rec_locality = GetLocality(idx, update_direction);\n";
  general_solver += "            if (rec_locality <= Locality::LOCALVALID)\n";
  general_solver += "            {\n";
  general_solver += "                left_value = mid_value + 1;\n";
  general_solver += "            }\n";
  general_solver += "            else\n";
  general_solver += "            {\n";
  general_solver += "                right_value = mid_value;\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "        var_info_->cur_vars[idx] = left_value;\n";
  general_solver += "        cur_locality = Locality::ALTERNATIVE;\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "void general_solver::UpdateMomentum(int32_t idx, double update_value, "
      "Locality cur_locality, Locality &best_locality)\n";
  general_solver += "{\n";
  general_solver += "    double cur_obj;\n";
  general_solver += "    if (!SearchVars(var_info_->cur_vars))\n";
  general_solver += "    {\n";
  general_solver += "        if (cur_locality < best_locality)\n";
  general_solver += "        {\n";
  general_solver += "            ResetMomentum();\n";
  general_solver += "            best_locality = cur_locality;\n";
  general_solver += "        }\n";
  general_solver += "        if (cur_locality == best_locality)\n";
  general_solver += "        {\n";
  general_solver +=
      "            var_info_->target_val[idx] = var_info_->cur_vars[idx];\n";
  general_solver += "            momentum_info_->is_valid[idx] = true;\n";
  general_solver +=
      "            momentum_info_->cur_value[idx] = update_value;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetBestChoice()\n";
  general_solver += "{\n";
  general_solver += "    bool better_choice;\n";
  general_solver += "    bool make_sense;\n";
  general_solver += "    double cur_value = 0;\n";
  general_solver += "    bool has_chosen = false;\n";
  general_solver += "    double cur_momentum;\n";
  general_solver +=
      "    for (int32_t idx = 0; idx < var_info_->var_num; idx++)\n";
  general_solver += "    {\n";
  general_solver += "        if (momentum_info_->is_valid[idx])\n";
  general_solver += "        {\n";
  general_solver += "            momentum_info_->momentum[idx] *= "
                    "solver_config_.momentum_factor;\n";
  general_solver += "            momentum_info_->momentum[idx] += "
                    "momentum_info_->cur_value[idx] * (1 - "
                    "solver_config_.momentum_factor);\n";
  general_solver += "            better_choice = !has_chosen || "
                    "momentum_info_->momentum[idx] > cur_value;\n";
  general_solver += "            make_sense = var_info_->cur_vars[idx] != "
                    "var_info_->target_val[idx];\n";
  general_solver += "            if (better_choice && make_sense)\n";
  general_solver += "            {\n";
  general_solver += "                var_info_->chosen_var_idx = idx;\n";
  general_solver += "                has_chosen = true;\n";
  general_solver +=
      "                cur_value = momentum_info_->momentum[idx];\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    return var_info_->chosen_var_idx != -1;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::UpdateBestVar()\n";
  general_solver += "{\n";
  general_solver +=
      "    for (int32_t idx = 0; idx < var_info_->var_num; idx++)\n";
  general_solver += "    {\n";
  general_solver += "        if (var_info_->chosen_var_idx == idx)\n";
  general_solver += "        {\n";
  general_solver +=
      "            var_info_->cur_vars[idx] = var_info_->target_val[idx];\n";
  general_solver += "        }\n";
  general_solver += "        else\n";
  general_solver += "        {\n";
  general_solver += "            momentum_info_->momentum[idx] = 0;\n";
  general_solver += "        }\n";
  general_solver += "        momentum_info_->is_valid[idx] = false;\n";
  general_solver += "    }\n";
  general_solver +=
      "    UpdateLeqs(var_info_->cur_vars, -1, cons_info_->leqs);\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::LocateLoc(const UpdateInfo *update_info, uint32_t "
      "&step, Locality &cur_locality, Locality &best_locality)\n";
  general_solver += "{\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    double init_obj = update_info->init_obj;\n";
  general_solver += "    if (cur_locality <= best_locality)\n";
  general_solver += "    {\n";
  general_solver += "        GetFineLoc(update_info, step, cur_locality);\n";
  general_solver += "        if (!solver_config_.simple_ver && "
                    "SearchVars(var_info_->cur_vars))\n";
  general_solver += "        {\n";
  general_solver += "            GetPeerLoc(update_info, cur_locality);\n";
  general_solver += "        }\n";
  general_solver +=
      "        double update_value = init_obj - GetObj(var_info_->cur_vars);\n";
  general_solver += "        UpdateMomentum(idx, update_value, cur_locality, "
                    "best_locality);\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::TryLocate(int32_t idx, double "
                    "init_obj, Locality &best_locality)\n";
  general_solver += "{\n";
  general_solver += "    Locality cur_locality;\n";
  general_solver += "    uint32_t step = 0;\n";
  general_solver += "    UpdateDirection update_direction = "
                    "GetDescent(var_info_->cur_vars, idx, FuncInfo::LEQ);\n";
  general_solver += "    if (update_direction != UpdateDirection::NONE)\n";
  general_solver += "    {\n";
  general_solver +=
      "        uint32_t neg_thres = var_info_->cur_vars[idx] - 1;\n";
  general_solver += "        uint32_t pos_thres = var_info_->upper_bound[idx] "
                    "- var_info_->cur_vars[idx];\n";
  general_solver += "        uint32_t thres = (update_direction == "
                    "UpdateDirection::POSITIVE) ? pos_thres : neg_thres;\n";
  general_solver += "        UpdateInfo *update_info = new UpdateInfo(idx, "
                    "thres, update_direction, init_obj);\n";
  general_solver +=
      "        if (GetCoarseLoc(update_info, step, cur_locality))\n";
  general_solver += "        {\n";
  general_solver += "            if (!LocateLoc(update_info, step, "
                    "cur_locality, best_locality))\n";
  general_solver += "            {\n";
  general_solver += "                return false;\n";
  general_solver += "            }\n";
  general_solver +=
      "            UpdateCurVarVal(var_info_->rec_vars[idx], idx);\n";
  general_solver += "        }\n";
  general_solver += "        delete update_info;\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::LocateRegion()\n";
  general_solver += "{\n";
  general_solver += "    Locality best_locality = Locality::REJECT;\n";
  general_solver += "    double init_obj = GetObj(var_info_->cur_vars);\n";
  general_solver +=
      "    for (int32_t idx = 0; idx < var_info_->var_num; idx++)\n";
  general_solver += "    {\n";
  general_solver += "        if (!var_info_->update_last[idx])\n";
  general_solver += "        {\n";
  general_solver += "            TryLocate(idx, init_obj, best_locality);\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver +=
      "    if (has_feasible_ || best_locality == Locality::REJECT)\n";
  general_solver += "    {\n";
  general_solver +=
      "        for (int32_t idx = 0; idx < var_info_->var_num; idx++)\n";
  general_solver += "        {\n";
  general_solver += "            if (var_info_->update_last[idx])\n";
  general_solver += "            {\n";
  general_solver +=
      "                TryLocate(idx, init_obj, best_locality);\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver +=
      "    if (best_locality == Locality::REJECT || !GetBestChoice())\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "    UpdateBestVar();\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "TunePriority general_solver::GetTunePriority(int32_t idx, "
                    "double rec_obj, double &cur_obj)\n";
  general_solver += "{\n";
  general_solver += "    cur_obj = GetObj(var_info_->cur_vars);\n";
  general_solver += "    int32_t last_update = var_info_->rec_vars[idx] - "
                    "var_info_->history_vars[idx];\n";
  general_solver += "    int32_t next_update = var_info_->cur_vars[idx] - "
                    "var_info_->rec_vars[idx];\n";
  general_solver += "    if (last_update * next_update < 0)\n";
  general_solver += "    {\n";
  general_solver += "        return TunePriority::TABU;\n";
  general_solver += "    }\n";
  general_solver += "    else if (cur_obj <= rec_obj)\n";
  general_solver += "    {\n";
  general_solver += "        if (CheckLocalValid(cons_info_->leqs, idx))\n";
  general_solver += "        {\n";
  general_solver += "            return (cur_obj < rec_obj) ? "
                    "TunePriority::HARMLESS : TunePriority::DILATED;\n";
  general_solver += "        }\n";
  general_solver += "        else\n";
  general_solver += "        {\n";
  general_solver += "            return (cur_obj < rec_obj) ? "
                    "TunePriority::NORMAL : (solver_config_.simple_ver ? "
                    "TunePriority::REFUSE : TunePriority::OTHER);\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    return solver_config_.simple_ver ? "
                    "TunePriority::REFUSE : TunePriority::OTHER;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::SearchLoc(const UpdateInfo *update_info, uint32_t "
      "&step, double &cur_obj, TunePriority &cur_priority)\n";
  general_solver += "{\n";
  general_solver += "    TunePriority rec_priority;\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    uint32_t thres = update_info->thres;\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver += "    double init_obj = update_info->init_obj;\n";
  general_solver +=
      "    while (step < SMIN(thres, solver_config_.search_length))\n";
  general_solver += "    {\n";
  general_solver += "        step++;\n";
  general_solver += "        UpdateCurVarVal(var_info_->rec_vars[idx] + "
                    "GetValue(update_direction) * step, idx);\n";
  general_solver +=
      "        rec_priority = GetTunePriority(idx, init_obj, cur_obj);\n";
  general_solver += "        if (rec_priority <= cur_priority)\n";
  general_solver += "        {\n";
  general_solver += "            cur_priority = rec_priority;\n";
  general_solver += "            break;\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    UpdateCurVarVal(var_info_->rec_vars[idx], idx);\n";
  general_solver += "    return rec_priority == cur_priority;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetHarmlessLoc(const UpdateInfo "
                    "*update_info, uint32_t &step, double &cur_obj)\n";
  general_solver += "{\n";
  general_solver += "    double rec_obj;\n";
  general_solver += "    int32_t update_value;\n";
  general_solver += "    TunePriority rec_priority;\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    uint32_t thres = update_info->thres;\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver +=
      "    var_info_->cur_vars[idx] = var_info_->rec_vars[idx];\n";
  general_solver += "    while (step < thres)\n";
  general_solver += "    {\n";
  general_solver +=
      "        step = solver_config_.simple_ver ? (step << 1) : (step + 1);\n";
  general_solver += "        update_value = Bound(var_info_->upper_bound[idx], "
                    "1, var_info_->rec_vars[idx], step, update_direction);\n";
  general_solver += "        UpdateCurVarVal(update_value, idx);\n";
  general_solver +=
      "        rec_priority = GetTunePriority(idx, cur_obj, rec_obj);\n";
  general_solver += "        if (rec_priority != TunePriority::HARMLESS)\n";
  general_solver += "        {\n";
  general_solver += "            step = solver_config_.simple_ver ? (step >> "
                    "1) : (step - 1);\n";
  general_solver += "            break;\n";
  general_solver += "        }\n";
  general_solver += "        cur_obj = rec_obj;\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::GetDilatedLoc(const UpdateInfo "
                    "*update_info, uint32_t &step)\n";
  general_solver += "{\n";
  general_solver += "    int32_t idx = update_info->idx;\n";
  general_solver += "    uint32_t update_value;\n";
  general_solver += "    uint32_t thres = update_info->thres;\n";
  general_solver +=
      "    UpdateDirection update_direction = update_info->update_direction;\n";
  general_solver += "    double cur_obj;\n";
  general_solver += "    double cur_cons;\n";
  general_solver += "    double init_obj = update_info->init_obj;\n";
  general_solver += "    double init_cons = update_info->init_cons;\n";
  general_solver += "    double pre_cons = init_cons;\n";
  general_solver += "    while (step < thres)\n";
  general_solver += "    {\n";
  general_solver +=
      "        step = solver_config_.simple_ver ? (step << 1) : (step + 1);\n";
  general_solver += "        update_value = Bound(var_info_->upper_bound[idx], "
                    "1, var_info_->rec_vars[idx], step, update_direction);\n";
  general_solver += "        UpdateCurVarVal(update_value, idx);\n";
  general_solver += "        cur_obj = GetObj(var_info_->cur_vars);\n";
  general_solver += "        cur_cons = GetBuffCost(var_info_->cur_vars);\n";
  general_solver += "        if (!CheckLocalValid(cons_info_->leqs, idx) || "
                    "(!IsEqual(init_obj, cur_obj)) || (cur_cons > pre_cons))\n";
  general_solver += "        {\n";
  general_solver += "            step = solver_config_.simple_ver ? (step >> "
                    "1) : (step - 1);\n";
  general_solver += "            break;\n";
  general_solver += "        }\n";
  general_solver += "        pre_cons = cur_cons;\n";
  general_solver += "    }\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "void general_solver::UpdateMomentum(int32_t idx, double update_value, "
      "TunePriority cur_priority, TunePriority &best_priority)\n";
  general_solver += "{\n";
  general_solver += "    if (!SearchVars(var_info_->cur_vars))\n";
  general_solver += "    {\n";
  general_solver += "        if (cur_priority < best_priority)\n";
  general_solver += "        {\n";
  general_solver += "            ResetMomentum();\n";
  general_solver += "            best_priority = cur_priority;\n";
  general_solver += "        }\n";
  general_solver += "        if (cur_priority == best_priority)\n";
  general_solver += "        {\n";
  general_solver +=
      "            if (update_value > momentum_info_->cur_value[idx] || "
      "!momentum_info_->is_valid[idx])\n";
  general_solver += "            {\n";
  general_solver += "                var_info_->target_val[idx] = "
                    "var_info_->cur_vars[idx];\n";
  general_solver += "                momentum_info_->is_valid[idx] = true;\n";
  general_solver +=
      "                momentum_info_->cur_value[idx] = update_value;\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::TuneLoc(const UpdateInfo *update_info, double "
      "cur_obj, uint32_t &step, TunePriority &cur_priority, TunePriority "
      "&best_priority)\n";
  general_solver += "{\n";
  general_solver += "    if (cur_priority <= best_priority)\n";
  general_solver += "    {\n";
  general_solver += "        uint32_t update_value;\n";
  general_solver += "        int32_t idx = update_info->idx;\n";
  general_solver += "        UpdateDirection update_direction = "
                    "update_info->update_direction;\n";
  general_solver += "        double init_obj = update_info->init_obj;\n";
  general_solver += "        double init_cons = update_info->init_cons;\n";
  general_solver += "        if (cur_priority == TunePriority::HARMLESS)\n";
  general_solver += "        {\n";
  general_solver += "            GetHarmlessLoc(update_info, step, cur_obj);\n";
  general_solver += "        }\n";
  general_solver += "        else if (cur_priority == TunePriority::DILATED)\n";
  general_solver += "        {\n";
  general_solver += "            if (GetDescent(var_info_->cur_vars, idx, "
                    "FuncInfo::BUFFER) != update_direction)\n";
  general_solver += "            {\n";
  general_solver += "                GetDilatedLoc(update_info, step);\n";
  general_solver += "            }\n";
  general_solver += "            else\n";
  general_solver += "            {\n";
  general_solver += "                cur_priority = solver_config_.simple_ver "
                    "? TunePriority::REFUSE : TunePriority::OTHER;\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "        update_value = Bound(var_info_->upper_bound[idx], "
                    "1, var_info_->rec_vars[idx], step, update_direction);\n";
  general_solver += "        UpdateCurVarVal(update_value, idx);\n";
  general_solver += "        UpdateMomentum(idx, (init_obj - cur_obj), "
                    "cur_priority, best_priority);\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::TryTune(int32_t idx, UpdateDirection "
                    "update_direction, double init_obj, double init_cons, "
                    "TunePriority &best_priority)\n";
  general_solver += "{\n";
  general_solver += "    uint32_t step = 0;\n";
  general_solver += "    uint32_t pos_thres = var_info_->upper_bound[idx] - "
                    "var_info_->cur_vars[idx];\n";
  general_solver += "    uint32_t neg_thres = var_info_->cur_vars[idx] - 1;\n";
  general_solver += "    uint32_t thres = (update_direction == "
                    "UpdateDirection::POSITIVE) ? pos_thres : neg_thres;\n";
  general_solver += "    double cur_obj;\n";
  general_solver += "    TunePriority cur_priority = (thres > 0) ? "
                    "best_priority : TunePriority::REFUSE;\n";
  general_solver += "    if (thres > 0)\n";
  general_solver += "    {\n";
  general_solver += "        UpdateInfo *update_info = new UpdateInfo(idx, "
                    "thres, update_direction, init_obj, init_cons);\n";
  general_solver +=
      "        if (SearchLoc(update_info, step, cur_obj, cur_priority))\n";
  general_solver += "        {\n";
  general_solver += "            if (!TuneLoc(update_info, cur_obj, step, "
                    "cur_priority, best_priority))\n";
  general_solver += "            {\n";
  general_solver += "                return false;\n";
  general_solver += "            }\n";
  general_solver +=
      "            UpdateCurVarVal(var_info_->rec_vars[idx], idx);\n";
  general_solver += "        }\n";
  general_solver += "        delete update_info;\n";
  general_solver += "    }\n";
  general_solver += "    return cur_priority >= TunePriority::NORMAL;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::FineTune()\n";
  general_solver += "{\n";
  general_solver += "    double init_obj = GetObj(var_info_->cur_vars);\n";
  general_solver +=
      "    double init_cons = GetBuffCost(var_info_->cur_vars);\n";
  general_solver += "    RecordBestVarVal(init_obj);\n";
  general_solver += "    TunePriority best_priority = TunePriority::TABU;\n";
  general_solver +=
      "    for (int32_t idx = 0; idx < var_info_->var_num; idx++)\n";
  general_solver += "    {\n";
  general_solver +=
      "        if (TryTune(idx, UpdateDirection::POSITIVE, init_obj, "
      "init_cons, best_priority) || !solver_config_.simple_ver)\n";
  general_solver += "        {\n";
  general_solver += "            TryTune(idx, UpdateDirection::NEGATIVE, "
                    "init_obj, init_cons, best_priority);\n";
  general_solver += "        }\n";
  general_solver += "    }\n";
  general_solver += "    if (!GetBestChoice())\n";
  general_solver += "    {\n";
  general_solver += "        return false;\n";
  general_solver += "    }\n";
  general_solver += "    UpdateBestVar();\n";
  general_solver += "    return true;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "bool general_solver::RecordBestVarVal(double obj)\n";
  general_solver += "{\n";
  general_solver += "    if (is_feasible_)\n";
  general_solver += "    {\n";
  general_solver += "        double cons = GetBuffCost(var_info_->cur_vars);\n";
  general_solver +=
      "        result_->AddVarVal(var_info_->cur_vars, obj, cons);\n";
  general_solver += "        return true;\n";
  general_solver += "    }\n";
  general_solver += "    return false;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver +=
      "bool general_solver::Run(int32_t &solution_num, uint32_t *solutions)\n";
  general_solver += "{\n";
  general_solver += "    int32_t iter = 1;\n";
  general_solver += "    has_feasible_ = false;\n";
  general_solver += "    while (iter <= solver_config_.iterations)\n";
  general_solver += "    {\n";
  general_solver += "        Initialize(iter);\n";
  general_solver += "        if (solver_config_.get_log)\n";
  general_solver += "        {\n";
  general_solver += "            PrintCurVars(iter);\n";
  general_solver += "        }\n";
  general_solver += "        if (!is_feasible_)\n";
  general_solver += "        {\n";
  general_solver += "            if (!LocateRegion())\n";
  general_solver += "            {\n";
  general_solver += "                break;\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "        else\n";
  general_solver += "        {\n";
  general_solver += "            if (SearchVars(var_info_->cur_vars))\n";
  general_solver += "            {\n";
  general_solver += "                break;\n";
  general_solver += "            }\n";
  general_solver +=
      "            visited_node_->GetVarVal(var_info_->cur_vars)->searched = "
      "true;\n";
  general_solver += "            if (!FineTune())\n";
  general_solver += "            {\n";
  general_solver += "                break;\n";
  general_solver += "            }\n";
  general_solver += "        }\n";
  general_solver += "        iter++;\n";
  general_solver += "    }\n";
  general_solver += "    result_->GetResult(solution_num, solutions);\n";
  general_solver += "    return solution_num > 0;\n";
  general_solver += "}\n";
  general_solver += "\n";
  general_solver += "int32_t general_solver::GetVarNum() const\n";
  general_solver += "{\n";
  general_solver += "    return var_info_->var_num;\n";
  general_solver += "}\n";
  return general_solver;
}

static const std::string GENERAL_SOLVER_CODE = GetGeneralSolver();
}
#endif