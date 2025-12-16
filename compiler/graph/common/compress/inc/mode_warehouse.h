/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * @brief compress type header file
 *
 * @file compress_type.h
 *
 * @version 1.0
 */
#ifndef MODE_WAREHOUSE
#define MODE_WAREHOUSE

namespace amctcmp {
enum CompressMode {
    MODE_A = 0, // mini mode:four unzip engines, two channels of ram
    MODE_B, // lite mode: one unzip engines, four channels of ram
    MODE_INVALID // invalid mode
};
} // amctcmp
#endif // MODE_WAREHOUSE
