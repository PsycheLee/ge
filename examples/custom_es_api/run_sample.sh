#!/bin/bash

echo "Start running custom es api sample"

set +u
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  echo -e "ERROR 环境变量ASCEND_HOME_PATH 未配置" >&2
  echo -e "ERROR 请先执行: source /usr/local/Ascend/latest/bin/setenv.bash  " >&2
  echo -e "ERROR 或者手动配置: export ASCEND_HOME_PATH=/usr/local/Ascend/latest" >&2
  exit 1
fi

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