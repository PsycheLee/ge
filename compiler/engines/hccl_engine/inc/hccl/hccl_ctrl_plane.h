#ifndef HCCL_CTRL_PLANE_H_
#define HCCL_CTRL_PLANE_H_
 
#include <hccl/hccl_types.h>
 
#ifdef __cplusplus
extern "C" {
#endif // __cplusplus
extern HcclResult CommGetInstTopoTypeByNetLayer(HcclComm comm, uint32_t netLayer, uint32_t *topoType);
extern HcclResult CommGetInstSizeByNetLayer(HcclComm comm, uint32_t netLayer, uint32_t *rankNum);
#ifdef __cplusplus
}
#endif // __cplusplus
#endif // 