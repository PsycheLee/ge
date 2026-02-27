#ifndef ASCIR_COMMON_H_
#define ASCIR_COMMON_H_

namespace ge {
namespace ascir {
  bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list);
  [[nodiscard]] std::pair<std::vector<ge::DataType>, std::vector<ge::DataType>>
  GetConversionFromDtypeMap(const ge::AscNode &node, const std::map<ge::DataType, ge::DataType> &dtype_conversion_map);
  bool IsAllVecAxisContinuous(const ge::AscNode &node);
  Status ValidateShapeConsistency(const ge::AscNode &node, std::vector<size_t> support_brc_list = {});
  bool IsNodeHasScalarInput(const ge::AscNode &node);
  bool IsNodeFirstInputScalar(const ge::AscNode &node);
}  // namespace ascir
}  // namespace ge

#endif  // ASCIR_COMMON_H_