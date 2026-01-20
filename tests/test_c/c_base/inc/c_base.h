/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 */
#ifndef C_BASE_C_BASE_H
#define C_BASE_C_BASE_H
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#if defined(__cplusplus)
extern "C" {
#endif

#define SUCCESS 0

typedef void (*FnDestroy)(void *);

#define MEMBER_OFFSET(mainType, memberName) ((uintptr_t)(void *)(&(((mainType *)0)->memberName)))
#define GET_MAIN_BY_MEMBER(memberAddr, mainType, memberName) \
    ((mainType *)(void *)((uintptr_t)(void *)(memberAddr)-MEMBER_OFFSET(mainType, memberName)))

#if defined(__cplusplus)
}
#endif

#endif // C_BASE_C_BASE_H