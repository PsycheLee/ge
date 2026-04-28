# Install script for directory: /home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/home/wuzheng/workspace/ge/output")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "GCOV")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Install shared libraries without execute permission?
if(NOT DEFINED CMAKE_INSTALL_SO_NO_EXE)
  set(CMAKE_INSTALL_SO_NO_EXE "1")
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set default install directory permissions.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "/usr/bin/objdump")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/hcom_executor/cmake_install.cmake")
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/libhcom_graph_adaptor.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so"
         OLD_RPATH "/home/wuzheng/Ascend/cann-9.0.0/lib:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/Ascend/cann-9.0.0/lib64:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_graph_adaptor.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/libhcom_executor.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so"
         OLD_RPATH "/home/wuzheng/Ascend/cann-9.0.0/lib:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/Ascend/cann-9.0.0/lib64:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_executor.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/libhcom_opskernel_builder.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so"
         OLD_RPATH "/home/wuzheng/Ascend/cann-9.0.0/lib:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/Ascend/cann-9.0.0/lib64:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_opskernel_builder.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/libhcom_gradtune_opskernel_builder.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so"
         OLD_RPATH "/home/wuzheng/Ascend/cann-9.0.0/lib:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/Ascend/cann-9.0.0/lib64:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libhcom_gradtune_opskernel_builder.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

