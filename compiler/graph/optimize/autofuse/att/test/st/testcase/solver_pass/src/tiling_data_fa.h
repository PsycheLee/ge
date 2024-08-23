#ifndef ATT_TILING_DATA_H_
#define ATT_TILING_DATA_H_
#include <stdint.h>
namespace att {
#define Status uint64_t
#define SUCCESS 0U
#define FAILED 1U
struct TilingData {
  // input of tiling_data0
  uint32_t B;
void set_B(const uint32_t value)
{
B = value;
}
uint32_t get_B() const
{
  return B;
}
  uint32_t D;
void set_D(const uint32_t value)
{
D = value;
}
uint32_t get_D() const
{
  return D;
}
  uint32_t G;
void set_G(const uint32_t value)
{
G = value;
}
uint32_t get_G() const
{
  return G;
}
  uint32_t N;
void set_N(const uint32_t value)
{
N = value;
}
uint32_t get_N() const
{
  return N;
}
  uint32_t S1;
void set_S1(const uint32_t value)
{
S1 = value;
}
uint32_t get_S1() const
{
  return S1;
}
  uint32_t S2;
void set_S2(const uint32_t value)
{
S2 = value;
}
uint32_t get_S2() const
{
  return S2;
}
  // output of tiling_data0
  uint32_t bngs1Tb_size;
void set_bngs1Tb_size(const uint32_t value)
{
bngs1Tb_size = value;
}
uint32_t get_bngs1Tb_size() const
{
  return bngs1Tb_size;
}
  uint32_t s1t_size;
void set_s1t_size(const uint32_t value)
{
s1t_size = value;
}
uint32_t get_s1t_size() const
{
  return s1t_size;
}
  uint32_t s1tt2_size;
void set_s1tt2_size(const uint32_t value)
{
s1tt2_size = value;
}
uint32_t get_s1tt2_size() const
{
  return s1tt2_size;
}
  uint32_t s1tt_size;
void set_s1tt_size(const uint32_t value)
{
s1tt_size = value;
}
uint32_t get_s1tt_size() const
{
  return s1tt_size;
}
  uint32_t s2t_size;
void set_s2t_size(const uint32_t value)
{
s2t_size = value;
}
uint32_t get_s2t_size() const
{
  return s2t_size;
}
  uint32_t GM;
void set_GM(const uint32_t value)
{
GM = value;
}
uint32_t get_GM() const
{
  return GM;
}
  uint32_t UB;
void set_UB(const uint32_t value)
{
UB = value;
}
uint32_t get_UB() const
{
  return UB;
}
  uint32_t CORENUM;
void set_CORENUM(const uint32_t value)
{
CORENUM = value;
}
uint32_t get_CORENUM() const
{
  return CORENUM;
}
  uint32_t BL;
void set_BL(const uint32_t value)
{
BL = value;
}
uint32_t get_BL() const
{
  return BL;
}
TCubeTiling bmm1_tiling;
TCubeTiling bmm2_tiling;
SoftMaxTiling flashSoftmax_tiling;
};
Status GetTiling(TilingData &tiling_data, uint32_t tilingCaseId);
} // namespace att
#endif
