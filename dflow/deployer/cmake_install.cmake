# Install script for directory: /home/wuzheng/workspace/ge/dflow/deployer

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

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/dflow/deployer/libnpu_sched_model_loader.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so"
         OLD_RPATH "/home/wuzheng/workspace/ge/dflow/base:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/Ascend/cann-9.0.0/lib64:/home/wuzheng/workspace/ge/tests/depends/ascendcl:/home/wuzheng/workspace/ge/tests/depends/runtime:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libnpu_sched_model_loader.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE SHARED_LIBRARY FILES "/home/wuzheng/workspace/ge/dflow/deployer/libmodel_deployer.so")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so"
         OLD_RPATH "/home/wuzheng/workspace/ge/dflow/base:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/Ascend/cann-9.0.0/lib64:/home/wuzheng/workspace/ge/tests/depends/ascendcl:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/stub_lib:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/libmodel_deployer.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE EXECUTABLE FILES "/home/wuzheng/workspace/ge/dflow/deployer/deployer_daemon")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon"
         OLD_RPATH "/home/wuzheng/workspace/ge/dflow/deployer:/home/wuzheng/workspace/ge/api/acl/acl_model:/home/wuzheng/workspace/ge/dflow/base:/home/wuzheng/workspace/ge/tests/depends/ascendcl:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/workspace/ge/runtime/om2:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/Ascend/cann-9.0.0/lib64:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/stub_lib:/home/wuzheng/workspace/ge/tests/depends/mmpa:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/deployer_daemon")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE EXECUTABLE FILES "/home/wuzheng/workspace/ge/dflow/deployer/npu_executor_main")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main"
         OLD_RPATH "/home/wuzheng/workspace/ge/stub_lib:/home/wuzheng/workspace/ge/dflow/deployer:/home/wuzheng/workspace/ge/dflow/base:/home/wuzheng/workspace/ge/api/acl/acl_model:/home/wuzheng/workspace/ge/tests/depends/profiler:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/runtime/om2:/home/wuzheng/Ascend/cann-9.0.0/lib64:/home/wuzheng/workspace/ge/tests/depends/ascendcl:/home/wuzheng/workspace/ge/tests/depends/runtime:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/npu_executor_main")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main"
         RPATH "")
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE EXECUTABLE FILES "/home/wuzheng/workspace/ge/dflow/deployer/host_cpu_executor_main")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main"
         OLD_RPATH "/home/wuzheng/workspace/ge/stub_lib:/home/wuzheng/workspace/ge/dflow/deployer:/home/wuzheng/workspace/ge/dflow/base:/home/wuzheng/workspace/ge/api/acl/acl_model:/home/wuzheng/workspace/ge/tests/depends/profiler:/home/wuzheng/workspace/ge/tests/depends/mmpa:/home/wuzheng/workspace/ge/tests/depends/ascendcl:/home/wuzheng/workspace/ge/tests/depends/runtime:/home/wuzheng/workspace/ge/runtime/v2:/home/wuzheng/workspace/ge/runtime/v1:/home/wuzheng/workspace/ge/base:/home/wuzheng/workspace/ge/graph_metadef/exe_graph:/home/wuzheng/workspace/ge/graph_metadef/register:/home/wuzheng/workspace/ge/graph_metadef/graph:/home/wuzheng/workspace/ge/output/third_party/ascend_protobuf/lib:/home/wuzheng/workspace/ge/tests/depends/slog:/home/wuzheng/workspace/ge/tests/depends/platform:/home/wuzheng/workspace/ge/runtime/om2:/home/wuzheng/Ascend/cann-9.0.0/lib64:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/host_cpu_executor_main")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE FILE FILES "/home/wuzheng/workspace/ge/dflow/deployer/monitor.sh")
endif()

