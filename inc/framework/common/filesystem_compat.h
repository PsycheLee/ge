/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_FRAMEWORK_COMMON_FILESYSTEM_COMPAT_H_
#define GE_FRAMEWORK_COMMON_FILESYSTEM_COMPAT_H_

/**
 * @brief Filesystem compatibility header
 * 
 * This header provides a unified interface for filesystem operations across
 * different compiler versions. It automatically selects the appropriate
 * filesystem implementation based on compiler capabilities.
 * 
 * For GCC 7.3 and earlier, it uses std::experimental::filesystem (requires -lstdc++fs)
 * For GCC 8+ and other modern compilers, it uses std::filesystem (C++17)
 */

// Check for standard filesystem support (C++17, GCC 8+, or Clang with libc++)
#if defined(__has_include)
  #if __has_include(<filesystem>)
    // Try standard filesystem first
    #include <filesystem>
    namespace fs = std::filesystem;
    #define GE_FS_STD_FILESYSTEM 1
  #elif __has_include(<experimental/filesystem>)
    // Fallback to experimental filesystem
    #include <experimental/filesystem>
    namespace fs = std::experimental::filesystem;
    #define GE_FS_EXPERIMENTAL_FILESYSTEM 1
  #else
    #error "No filesystem header available. Please ensure your compiler supports filesystem library."
  #endif
#else
  // Fallback for compilers without __has_include (GCC < 5)
  // GCC 8+ supports std::filesystem, GCC 7.x needs experimental
  #if defined(__GNUC__)
    #if __GNUC__ >= 8
      // GCC 8+ has std::filesystem
      #include <filesystem>
      namespace fs = std::filesystem;
      #define GE_FS_STD_FILESYSTEM 1
    #else
      // GCC 7.x (including 7.3) uses experimental filesystem
      #include <experimental/filesystem>
      namespace fs = std::experimental::filesystem;
      #define GE_FS_EXPERIMENTAL_FILESYSTEM 1
    #endif
  #elif defined(_MSC_VER)
    // MSVC 2017 15.7+ has std::filesystem
    #if _MSC_VER >= 1914
      #include <filesystem>
      namespace fs = std::filesystem;
      #define GE_FS_STD_FILESYSTEM 1
    #else
      #include <experimental/filesystem>
      namespace fs = std::experimental::filesystem;
      #define GE_FS_EXPERIMENTAL_FILESYSTEM 1
    #endif
  #else
    // Unknown compiler, try standard first
    #include <filesystem>
    namespace fs = std::filesystem;
    #define GE_FS_STD_FILESYSTEM 1
  #endif
#endif

// For GCC 7.x with experimental filesystem, we need to link -lstdc++fs
// This should be handled in CMakeLists.txt
#if defined(__GNUC__) && __GNUC__ < 8 && defined(GE_FS_EXPERIMENTAL_FILESYSTEM)
  // GCC 7.x needs -lstdc++fs linker flag
  // This is a compile-time note, actual linking is done in CMakeLists.txt
#endif

#endif  // GE_FRAMEWORK_COMMON_FILESYSTEM_COMPAT_H_
