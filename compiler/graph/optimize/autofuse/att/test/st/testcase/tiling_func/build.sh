TEST_PROJECT_PATH=$(dirname "$(realpath $0)")
echo "Set ATT_PROJECT_PATH to $TEST_PROJECT_PATH"
if [ -n "$ASCEND_INSTALL_PATH" ]
then
  ASCEND_INSTALL_PATH="$ASCEND_INSTALL_PATH"
elif [ -z $1 ]
then
  ASCEND_INSTALL_PATH="/home/jenkins/Ascend/ascend-toolkit/latest"
else
  ASCEND_INSTALL_PATH=$1
fi
BUILD_RELATIVE_PATH="build/"
THREAD_NUM=8
ARCH_NAME=$(uname -m)
ASCEND_3RD_LIB_PATH=${ASCEND_INSTALL_PATH}/$ARCH_NAME-linux/lib64

CMAKE_ARGS="-D ASCEND_INSTALL_PATH=${ASCEND_INSTALL_PATH} \
            -D ASCEND_3RD_LIB_PATH=${ASCEND_3RD_LIB_PATH}"
echo "CMAKE_ARGS is: $CMAKE_ARGS"

if [ -d "$BUILD_RELATIVE_PATH" ]
then
  rm -rf $BUILD_RELATIVE_PATH
  echo "rm -rf ${BUILD_RELATIVE_PATH}"
fi
mkdir ${BUILD_RELATIVE_PATH}
echo "mkdir ${BUILD_RELATIVE_PATH}"
cd ${BUILD_RELATIVE_PATH}
echo "cd ${BUILD_RELATIVE_PATH}"
cmake ${CMAKE_ARGS} ../
echo "cmake ${CMAKE_ARGS} ../"
if [ 0 -ne $? ]; then
  echo "execute command: cmake ${CMAKE_ARGS} .. failed."
  exit 1
fi
echo "Building code..."
# 联合编译
echo "make -j${THREAD_NUM}"
make -j${THREAD_NUM}
echo "chmod -R 777 ./"
chmod 777 *

so_directories=$(find ../../ -type f -name '*.so' -exec dirname {} \; | sort | uniq)
for dir in $so_directories; do
  export LD_LIBRARY_PATH=$dir:$LD_LIBRARY_PATH
  echo "Scans dir=$dir"
done
./tiling_func
if [ 0 -ne $? ]; then
  exit -1
fi
exit 0