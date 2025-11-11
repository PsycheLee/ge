#ifndef HCCL_EX_H
#define HCCL_EX_H
 
#include <hccl/base.h>
#ifdef __cplusplus
extern "C" {
#endif // __cplusplus
 
extern HcclResult HcclAllocComResourceByTiling(HcclComm comm, void* stream, void* Mc2Tiling, void** commContext);
#ifdef __cplusplus
}
#endif // __cplusplus
#endif // HCCL_EX_H