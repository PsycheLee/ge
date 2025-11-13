/**
 * @file model_config.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ACL_MODEL_CONFIG_API_H_
#define ACL_MODEL_CONFIG_API_H_
#include "acl/acl_mdl.h"

namespace acl {
bool CheckMdlConfigHandle(const aclmdlConfigHandle *const handle);
}

#endif // ACL_MODEL_CONFIG_API_H_
