#ifndef __AUTOFUSE_NDDMA_API_CALL_H__
#define __AUTOFUSE_NDDMA_API_CALL_H__

#include "../codegen_kernel.h"

namespace codegen {
class NddmaApiCall final : public ApiCall {
 public:
  explicit NddmaApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~NddmaApiCall() final = default;

  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  std::string &result) const override;
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;
 protected:
  Status ParseAttr(const ascir::NodeView &node) override;

 private:
  ge::Expression offset_ = ge::ops::Zero;
};
}  // namespace codegen
#endif  // __AUTOFUSE_NDDMA_API_CALL_H__
