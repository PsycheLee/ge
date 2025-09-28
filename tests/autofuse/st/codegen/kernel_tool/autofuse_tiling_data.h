#ifndef __Autofuse_Tiling_Data_H__
#define __Autofuse_Tiling_Data_H__
#include <stdint.h>
#define BEGIN_TILING_DATA_DEF(name) struct name {
#define TILING_DATA_FIELD_DEF(type, name) \
  type name; \
  inline void set_##name(type value) { name = value; } \
  inline type get_##name() { return name; }
#define END_TILING_DATA_DEF };
#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \
  struct_type filed_name;

BEGIN_TILING_DATA_DEF(ScheduleResult0G0TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF(uint32_t, corenum);
  TILING_DATA_FIELD_DEF(uint32_t, ub_size);
  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);
  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);
  TILING_DATA_FIELD_DEF(uint32_t, s0);
  TILING_DATA_FIELD_DEF(uint32_t, s1);
  TILING_DATA_FIELD_DEF(uint32_t, s2);
  TILING_DATA_FIELD_DEF(uint32_t, z1t_size);
  TILING_DATA_FIELD_DEF(uint32_t, z0z1Tb_size);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(ScheduleResult1G0TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF(uint32_t, corenum);
  TILING_DATA_FIELD_DEF(uint32_t, ub_size);
  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);
  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);
  TILING_DATA_FIELD_DEF(uint32_t, s0);
  TILING_DATA_FIELD_DEF(uint32_t, s1);
  TILING_DATA_FIELD_DEF(uint32_t, s2);
  TILING_DATA_FIELD_DEF(uint32_t, z1t_size);
  TILING_DATA_FIELD_DEF(uint32_t, z0z1Tb_size);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(AutofuseTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF(uint32_t, corenum);
  TILING_DATA_FIELD_DEF(uint32_t, ub_size);
  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);
  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);
  TILING_DATA_FIELD_DEF_STRUCT(ScheduleResult0G0TilingData, schedule_result0_g0_tiling_data);
  TILING_DATA_FIELD_DEF_STRUCT(ScheduleResult1G0TilingData, schedule_result1_g0_tiling_data);
END_TILING_DATA_DEF;

#endif
