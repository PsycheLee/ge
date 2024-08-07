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
#ifndef SOLVER_H
#define SOLVER_H
#include <vector>
#include <iostream>
#include <cstdint>
#include "gtest/gtest.h"

#define private public

enum class Locality
{
    GLOBALVALID = 0,
    LOCALVALID = 1,
    CROSSREGION = 2,
    INVALID = 3,
    ALTERNATIVE = 4,
    REJECT = 5,
};

enum class TunePriority
{
    HARMLESS = 0,
    DILATED = 1,
    NORMAL = 2,
    OTHER = 3,
    TABU = 4,
    REFUSE = 5,
};

enum class FuncInfo
{
    LEQ = 0,
    BUFFER = 1,
};

enum class UpdateDirection
{
    POSITIVE = 0,
    NONE = 1,
    NEGATIVE = 2,
};

struct UpdateInfo
{
    int32_t idx{0};
    uint32_t thres{0u};
    UpdateDirection update_direction{UpdateDirection::NONE};
    double init_obj{0};
    double init_cons{0};
    UpdateInfo(int32_t idx, uint32_t thres, UpdateDirection direction, double obj = 0, double cons = 0) : idx(idx), thres(thres), update_direction(direction), init_obj(obj), init_cons(cons) {}
};

struct Node
{
    uint32_t value{0u};
    bool searched{false};
    Node *next_val{nullptr};
    Node *next_var{nullptr};
    Node *next_node{nullptr};
    explicit Node(uint32_t val) : value(val) {}
};

class VisitedNode
{
public:
    explicit VisitedNode(int32_t var_num) : depth(var_num)
    {
        head = new Node(0);
        tail = head;
    }
    ~VisitedNode()
    {
        Node *temp;
        Node *cur = head;
        while (cur != nullptr)
        {
            temp = cur;
            cur = cur->next_node;
            delete temp;
        }
    }
    Node *GetVarVal(uint32_t *vars);

private:
    int32_t depth{0};
    Node *head{nullptr};
    Node *tail{nullptr};
};

struct SolverInput
{
    int32_t var_num{0};
    int32_t leq_num{0};
    uint32_t *upper_bound{nullptr};
    uint32_t *cur_vars{nullptr};
    bool *update_last{nullptr};
};

struct SolverConfig
{
    uint32_t top_num{5u};
    uint32_t search_length{1u};
    uint32_t iterations{500u};
    bool simple_ver{false};
    bool get_log{true};
    double momentum_factor{0.9};
};

class VarVal
{
public:
    ~VarVal()
    {
        delete[] vars_;
    }
    void GetVarInfo(double &obj, double &cons) const;
    void GetVars(uint32_t *vars);
    bool SetVarVal(int32_t var_num, double obj, double cons, uint32_t *varval);

private:
    int32_t var_num_{0};
    double obj_{0};
    double cons_{0};
    uint32_t *vars_{nullptr};
};

class Result
{
public:
    ~Result()
    {
        for (int32_t i = 0; i < solution_num_; i++)
        {
            delete solution_[i];
        }
        delete[] solution_;
    }
    bool SetResult(int32_t top_num, int32_t var_num);
    bool AddVarVal(uint32_t *vars, double obj, double cons);
    bool GetResult(int32_t &solution_num, uint32_t *solution);

private:
    int32_t top_n_{0};
    int32_t var_num_{0};
    int32_t solution_num_{0};
    VarVal **solution_{nullptr};
};

struct VarInfo
{
    int32_t var_num{0};
    int32_t chosen_var_idx{-1};
    uint32_t *upper_bound{nullptr};
    uint32_t *history_vars{nullptr};
    uint32_t *rec_vars{nullptr};
    uint32_t *cur_vars{nullptr};
    uint32_t *target_val{nullptr};
    bool *update_last{nullptr};
    ~VarInfo()
    {
        delete[] upper_bound;
        delete[] history_vars;
        delete[] rec_vars;
        delete[] cur_vars;
        delete[] target_val;
        delete[] update_last;
    }
};

struct ConsInfo
{
    int32_t leq_num{0};
    double *leqs{nullptr};
    ~ConsInfo()
    {
        delete[] leqs;
    }
};

struct Momentum
{
    double *momentum{nullptr};
    double *cur_value{nullptr};
    bool *is_valid{nullptr};
    ~Momentum()
    {
        delete[] momentum;
        delete[] cur_value;
        delete[] is_valid;
    }
};

class GeneralSolver
{
public:
    explicit GeneralSolver(const SolverConfig &config)
    {
        solver_config_ = config;
    }
    ~GeneralSolver()
    {
        delete var_info_;
        delete cons_info_;
        delete momentum_info_;
        delete visited_node_;
        delete result_;
    }

    bool Init(const SolverInput &input);
    bool Run(int32_t &solution_num, uint32_t *solutions);

    int32_t GetVarNum() const;
    bool SetCurVars(uint32_t *vars);
    bool SetUpperBound(uint32_t *upper_bound);

    void PrintCurVars(int32_t iter);

    double GetFuncVal(uint32_t *vars, FuncInfo func_info);
    UpdateDirection GetDescent(uint32_t *vars, int32_t idx, FuncInfo func_info);

    virtual void MapVarVal(uint32_t *vars) = 0;
    virtual double GetObj(uint32_t *vars) = 0;
    virtual double GetBuffCost(uint32_t *vars) = 0;
    virtual double GetLeqCost(uint32_t *vars) = 0;
    virtual bool CheckLocalValid(double *leqs, int32_t idx) = 0;
    virtual void UpdateLeqs(uint32_t *vars, int32_t idx, double *leqs) = 0;

private:
    bool SetVarInfo(const SolverInput &input);
    bool SetConsInfo(int32_t leq_num);
    bool SetMomentum(int32_t var_num);
    bool SetResult(int32_t top_num, int32_t var_num);

    bool SetSolverInput(const SolverInput &input);
    bool SearchVars(uint32_t *vars) const;
    bool UpdateCurVarVal(uint32_t value, int32_t idx);

    Locality GetLocality(int32_t idx, UpdateDirection update_direction);
    bool GetCoarseLoc(const UpdateInfo *update_info, uint32_t &step, Locality &cur_locality);
    bool GetFineLoc(const UpdateInfo *update_info, uint32_t &step, Locality &cur_locality);
    bool GetPeerLoc(const UpdateInfo *update_info, Locality &cur_locality);
    bool LocateLoc(const UpdateInfo *update_info, uint32_t &step, Locality &cur_locality, Locality &best_locality);
    bool TryLocate(int32_t idx, double init_obj, Locality &best_locality);

    TunePriority GetTunePriority(int32_t idx, double rec_obj, double &cur_obj);
    bool SearchLoc(const UpdateInfo *update_info, uint32_t &step, double &cur_obj, TunePriority &cur_priority);
    bool GetHarmlessLoc(const UpdateInfo *update_info, uint32_t &step, double &cur_obj);
    bool GetDilatedLoc(const UpdateInfo *update_info, uint32_t &step);
    bool TuneLoc(const UpdateInfo *update_info, double cur_obj, uint32_t &step, TunePriority &cur_priority, TunePriority &best_priority);
    bool TryTune(int32_t idx, UpdateDirection update_direction, double init_obj, double init_cons, TunePriority &best_priority);

    bool CheckValid() const;
    void ResetMomentum();
    void UpdateMomentum(int32_t idx, double update_value, Locality cur_locality, Locality &best_locality);
    void UpdateMomentum(int32_t idx, double update_value, TunePriority cur_priority, TunePriority &best_priority);
    bool GetBestChoice();
    bool UpdateBestVar();

    void Initialize(int32_t iter);
    bool LocateRegion();
    bool FineTune();
    bool RecordBestVarVal(double obj);
    bool is_feasible_{false};
    bool has_feasible_{false};

    SolverConfig solver_config_;
    Result *result_{nullptr};
    VarInfo *var_info_{nullptr};
    ConsInfo *cons_info_{nullptr};
    Momentum *momentum_info_{nullptr};
    VisitedNode *visited_node_{nullptr};
};

inline int32_t SMAX(int32_t a, int32_t b)
{
    return (a > b) ? a : b;
}

inline uint32_t SMAX(uint32_t a, uint32_t b)
{
    return (a > b) ? a : b;
}

inline int32_t SMIN(int32_t a, int32_t b)
{
    return (a < b) ? a : b;
}

inline uint32_t SMIN(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

inline bool IsEqual(double a, double b)
{
    const double epsilon = 0.001;
    double abs = (a > b) ? (a - b) : (b - a);
    return abs < epsilon;
}

inline int32_t GetValue(UpdateDirection update_direction)
{
    const int32_t positive = 1;
    const int32_t none = 0;
    const int32_t negative = -1;
    return (update_direction == UpdateDirection::POSITIVE) ? positive : (update_direction == UpdateDirection::NEGATIVE ? negative : none);
}

inline uint32_t Bound(uint32_t upper_bound, uint32_t lower_bound, uint32_t val, uint32_t step, UpdateDirection direction)
{
    if (direction == UpdateDirection::POSITIVE)
    {
        return (step + val > upper_bound) ? upper_bound : (step + val);
    }
    return (step > val) ? lower_bound : ((val - step < lower_bound) ? lower_bound : (val - step));
}
#undef private

#endif