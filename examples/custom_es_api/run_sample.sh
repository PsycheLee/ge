#!/bin/bash

echo "Start running custom es api sample"

if [ -z "${ASCEND_INSTALL_PATH}" ]; then
    echo "ASCEND_INSTALL_PATH does not exist"
    exit 1
fi
echo "ASCEND_INSTALL_PATH is ${ASCEND_INSTALL_PATH}"

echo "Start sourcing setenv.bash"
source "${ASCEND_INSTALL_PATH}/latest/bin/setenv.bash"

if [ -d "build" ]; then
    echo "Deleting build folder"
    rm -rf "build"
    echo "Build folder deleted"
fi

echo "Create and enter build folder"
mkdir build
cd build

echo "Start cmake"
cmake .. && cmake --build .

if [ -f "my_app" ]; then
    echo "Start executing my_app"
    ./my_app
else
    echo "Executable my_app doesn't exist"
fi