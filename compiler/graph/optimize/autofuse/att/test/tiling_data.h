#ifndef ATT_TILING_DATA_H_
#define ATT_TILING_DATA_H_
#include <stdint.h>
namespace att {
#define Status uint64_t
#define SUCCESS 0U
#define FAILED 1U
struct TilingData {
  // input of tilingData0
  uint32_t m_size;
  uint32_t n_size;
  // output of tilingData0
  uint32_t basem_size;
  uint32_t basen_size;
  uint32_t stepm_size;
  uint32_t stepn_size;
  uint32_t tilem_size;
  uint32_t tilen_size;
};
Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId);
} // namespace att
#endif
