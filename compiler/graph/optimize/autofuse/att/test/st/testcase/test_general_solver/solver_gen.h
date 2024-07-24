#ifndef ATT_SOLVER_GEN_H_
#define ATT_SOLVER_GEN_H_
#include <string>

namespace att {
class SolverGen {
public:
  SolverGen(std::string tiling_case_id) : tiling_case_id_(tiling_case_id) {};
  virtual ~SolverGen() = default;

protected:
  virtual std::string GenSolverImpl() = 0;
  virtual std::string GenSolverInvoke() = 0;
  std::string tiling_case_id_;
};
} // namespace att
#endif