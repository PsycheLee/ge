# Install script for directory: /mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/usr/local")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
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
  if(EXISTS "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so")
    file(RPATH_CHECK
         FILE "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so"
         RPATH "")
  endif()
  list(APPEND CMAKE_ABSOLUTE_DESTINATION_FILES
   "/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so")
  if(CMAKE_WARN_ON_ABSOLUTE_INSTALL_DESTINATION)
    message(WARNING "ABSOLUTE path INSTALL DESTINATION : ${CMAKE_ABSOLUTE_DESTINATION_FILES}")
  endif()
  if(CMAKE_ERROR_ON_ABSOLUTE_INSTALL_DESTINATION)
    message(FATAL_ERROR "ABSOLUTE path INSTALL DESTINATION forbidden (by caller): ${CMAKE_ABSOLUTE_DESTINATION_FILES}")
  endif()
file(INSTALL DESTINATION "/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build" TYPE SHARED_LIBRARY FILES "/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so")
  if(EXISTS "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so")
    file(RPATH_CHANGE
         FILE "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so"
         OLD_RPATH "/home/developer/Ascend/cann-9.0.0/lib64:/opt/buildtools/Python-3.11.4/lib/python3.11/site-packages/torch_npu/lib:/opt/buildtools/Python-3.11.4/lib:/opt/buildtools/Python-3.11.4/lib/python3.11/site-packages/torch/lib:"
         NEW_RPATH "")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" "$ENV{DESTDIR}/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so")
    endif()
  endif()
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
endif()

if("x${CMAKE_INSTALL_COMPONENT}x" STREQUAL "xUnspecifiedx" OR NOT CMAKE_INSTALL_COMPONENT)
  
    message(STATUS "")
    message(STATUS "===================================================")
    message(STATUS "Installation of tilelang_add_custom completed!")
    message(STATUS "Generated files are:")
    message(STATUS "  /mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/libcust_opapi.so")
    message(STATUS "Please set environment variables:")
    message(STATUS "  export ASCEND_CUSTOM_OPP_PATH=/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build:$ASCEND_CUSTOM_OPP_PATH")

endif()

if(CMAKE_INSTALL_COMPONENT)
  set(CMAKE_INSTALL_MANIFEST "install_manifest_${CMAKE_INSTALL_COMPONENT}.txt")
else()
  set(CMAKE_INSTALL_MANIFEST "install_manifest.txt")
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
file(WRITE "/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/tilelang_add_ge_codegen/build/${CMAKE_INSTALL_MANIFEST}"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
