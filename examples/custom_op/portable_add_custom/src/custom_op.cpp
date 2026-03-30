/**
 * Portable custom op entry for portable_add_custom.
 * Task2: wired with a real registration class, kernel launch path to be completed in follow-up tasks.
 */

#if __has_include("graph/custom_op.h")
#include "graph/custom_op.h"
using namespace ge;

class AddCustom : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_FAILED;
  }
};

REG_AUTO_MAPPING_OP(AddCustom);
#else
extern "C" int portable_add_custom_placeholder_symbol() {
  return 0;
}
#endif
