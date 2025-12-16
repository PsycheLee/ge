/**
 * @file resource_manager.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef TRUNK_PROJ_RESOURCE_MANAGER_H
#define TRUNK_PROJ_RESOURCE_MANAGER_H

#include <vector>
#include "acl/acl_base.h"

namespace acl {
class ResourceManager {
public:
    explicit ResourceManager(const aclrtContext context);
    ~ResourceManager();

    ResourceManager(const ResourceManager &) = delete;
    ResourceManager &operator=(const ResourceManager &) = delete;
    ResourceManager &operator=(ResourceManager &&) = delete;
    ResourceManager(ResourceManager &&) = delete;

    aclError GetMemory(void **const address, const size_t size);

private:
    std::vector<void *> pending_mem_;
    void *current_mem_ = nullptr;
    size_t current_mem_size_ = 0UL;

    // used by release proc
    aclrtContext context_;
};
} // namespace acl

#endif // TRUNK_PROJ_RESOURCE_MANAGER_H
