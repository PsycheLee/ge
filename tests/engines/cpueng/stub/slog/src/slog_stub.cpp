/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "toolchain/dlog_pub.h"

#include <stdio.h>
#include <string.h>
#include <stdarg.h>

void dav_log(int module_id, const char *fmt, ...)
{
}

void DlogErrorInner(int module_id, const char *fmt, ...)
{
    dav_log(module_id, fmt);
}

void DlogWarnInner(int module_id, const char *fmt, ...)
{
    dav_log(module_id, fmt);
}

void DlogInfoInner(int module_id, const char *fmt, ...)
{
    dav_log(module_id, fmt);
}

void DlogDebugInner(int module_id, const char *fmt, ...)
{
    dav_log(module_id, fmt);
}

void DlogEventInner(int module_id, const char *fmt, ...)
{
    dav_log(module_id, fmt);
}

void DlogInner(int moduleId, int level, const char *fmt, ...)
{
    dav_log(moduleId, fmt);
}

int dlog_getlevel(int moduleId, int *enable_event)
{
    return 0;
}

int CheckLogLevel(int moduleId, int logLevel)
{
    return 0;
}
