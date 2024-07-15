/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef VECTOR_H_
#define VECTOR_H_
#include "base.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  size_t itemSize;
  size_t size;
  size_t capacity;
  uint8_t *data;
  FnDestroy pfnDestroyItem;
} Vector;

#define NewVector(objType) CreateVector(sizeof(objType))

void InitVector(Vector *vector, size_t itemSize);
static inline void SetVectorDestroyItem(Vector *vector, FnDestroy pfnDestroyItem) {
  vector->pfnDestroyItem = pfnDestroyItem;
};
void DeInitVector(Vector *vector);
Vector* CreateVector(size_t itemSize);
void DestroyVector(Vector *vector);
static inline size_t VectorSize(Vector *vector) { return vector->size; };
size_t ReSizeVector(Vector *vector, size_t size);
size_t CapacityVector(Vector *vector, size_t capacity);
void* EmplaceVector(Vector *vector, size_t index, void *data);
void* EmplaceBackVector(Vector *vector, void *data);
void* EmplaceHeadVector(Vector *vector, void *data);
void RemoveVector(Vector *vector, size_t index);
void* VectorAt(Vector *vector, size_t index);
#ifdef __cplusplus
}
#endif
#endif
