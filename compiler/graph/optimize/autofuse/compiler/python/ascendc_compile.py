import os
import sys
import shutil
import tempfile
import argparse
import subprocess
import platform
from typing import List
from tbe.common.platform.platform_info import get_soc_spec
PYF_PATH = os.path.dirname(os.path.realpath(__file__))
ASCEND_PATH = os.path.join(PYF_PATH, "..", "..", "..", "..", "latest")

class ExtractError(Exception):
    """Extract host stub base exception."""

class ArgumentError(ExtractError):
    """Argument error."""

def generate_cmake_lists(args: argparse.Namespace):
    # File Isolation Macro
    source = "cmake_minimum_required(VERSION 3.16.0)\n"
    source += "project(Ascend_C)\n"
    source += "set(CMAKE_CXX_STANDARD 17)\n"
    source += "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n\n"
    source += f"set(SOC_VERSION ascend910b1 CACHE STRING \"system on chip type\")\n"

    # 获取特定环境变量的值
    home_dir = os.environ.get('ASCEND_OPP_PATH')
    home_dir = os.path.realpath(home_dir + "/..")
    if not os.path.exists(home_dir):
        print('Error: Please set environment variable ASCEND_HOME_PATH')
        return ''

    source += f"set(ASCEND_CANN_PACKAGE_PATH \"{home_dir}\" CACHE PATH \"ASCEND CANN package installation directory\")\n"
    source += "set(RUN_MODE \"npu\" CACHE STRING \"run mode: npu\")\n"

    source += "set(CMAKE_BUILD_TYPE \"Release\" CACHE STRING \"Build type Release/Debug (default Debug)\" FORCE)\n"
    source += "set(CMAKE_INSTALL_PREFIX \"${CMAKE_CURRENT_LIST_DIR}/out\" CACHE STRING \"path for install()\" FORCE)\n\n"

    source += "if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)\n"
    source += "    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)\n"
    source += "elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)\n"
    source += "    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)\n"
    source += "elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake)\n"
    source += "    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake)\n"
    source += "else()\n"
    source += "    message(FATAL_ERROR \"ascendc_kernel_cmake does not exist, please check whether the cann package is installed.\")\n"
    source += "endif()\n\n"

    # replace __global micro for usr kernel function, and recover after usr kernel function
    source += "include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)\n\n"

    base_file = os.path.basename(args.output_file)
    base_host_files = os.path.basename(args.host_files)
    base_device_files = os.path.basename(args.device_files)

    print("base_file:", base_file)
    if base_file.endswith('.so'):
        base_file = base_file.rstrip('.so')
        print("base_file:", base_file)
    print("base_host_files:", base_host_files)
    print("base_device_files:", base_device_files)

    source += f"ascendc_library({base_file}_kernel STATIC\n"
    source += f"    build/{base_device_files}\n"
    source += ")\n\n"

    source += f"add_library({base_file} {args.lib_type}\n"
    source += f"    build/{base_host_files}\n"
    source += ")\n\n"

    source += f"set_target_properties({base_file} PROPERTIES\n"
    source += f"     OUTPUT_NAME {base_file}.so\n"
    source += f"     PREFIX \"\"\n"
    source += f"     SUFFIX \"\")\n"
    machine = platform.machine()

    source += f"target_link_libraries({base_file} PRIVATE {base_file}_kernel c_sec ascendalog platform tiling_api)\n"
    source += f"target_include_directories({base_file} PRIVATE\n"
    source += f"    {ASCEND_PATH}/include\n"
    source += f"    {ASCEND_PATH}/include/experiment\n"
    source += f"    {ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api/tiling/platform\n"
    source += "    )\n\n"
    source += f"target_compile_options({base_file} PRIVATE\n"
    source += ("    -O2 -fno-common -Werror -Wextra -Wfloat-equal -fvisibility=default -DLOG_CPP"
               " -ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=\n")
    source += ")\n\n"
    source += f"ascendc_compile_options({base_file}_kernel PRIVATE\n"
    source += "  -DHAVE_TILING\n"

    if args.compile_options is not None:
        source += f"  {args.compile_options}\n"

    source += ")\n\n"
    source += f"target_compile_definitions({base_file} PUBLIC AUTO_FUSE_HOST=1)\n"

    # 返回source
    return source

def parse_compile_args(argv: List[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument('--lib_type', default='SHARED', type=str, help='Generate lib type.')
    parser.add_argument('--host_files', type=str, required=True, help='Host file name.')
    parser.add_argument('--device_files', type=str, required=True, help='Device file name.')
    parser.add_argument('--compile_options',  help='Compile options.')
    parser.add_argument('--job', type=str, help='Jobs num.')
    parser.add_argument('--output_file', required=True, type=str, help='Destination directory.')
    parser.add_argument('--graph_name', default='autofuse', type=str, help='Graph name.')
    parser.add_argument('--output_path', default='', type=str, help='Output directory.')

    return parser.parse_args(argv)

def main(argv: List[str], temp_dir):
    """Main process."""
    # 解析编译的参数
    print(argv)
    args = parse_compile_args(argv)
    args.lib_type = str.upper(args.lib_type);

    # 生成CmakeList.txt
    source = generate_cmake_lists(args)
    if source == '' :
        print("Generate CMakeLists.txt failed")
        return False

    dst_dir = os.path.realpath(args.output_file)
    current_directory = os.getcwd()
    print("当前工作目录：", current_directory)
    print("传进来的临时目录路径:", temp_dir)

    # 切换到临时工作目录
    os.chdir(temp_dir)
    current_directory = os.getcwd()
    print("当前工作目录：", current_directory)

    with open(current_directory + "/CMakeLists.txt", "w") as cmake_file:
        cmake_file.write(source)

    cmake_command = ["cmake", "-S", ".", "-B", "./build"]

    # 运行CMake
    subprocess.run(cmake_command)

    # 定义 CMake 编译命令
    make_command = ["make", "-C", "./build", '-j']
    if args.job:
        make_command += [str(args.job)]
    print(make_command)
    # 编译生成so
    subprocess.run(make_command)

    # 拷贝so到目标目录
    source_dir = os.path.join(current_directory, 'build')

    dst_file = os.path.realpath(args.output_file)
    dst_dir_path = os.path.dirname(dst_file)
    if not os.path.exists(dst_dir_path):
        os.makedirs(dst_dir_path)
    so_file_name = os.path.basename(args.output_file)
    src_file = os.path.join(source_dir, so_file_name)

    print("源文件的完整路径:", src_file)
    print("目标文件的完整路径:", dst_file)

    shutil.copy(src_file, dst_file)
    print(f'文件 {so_file_name} 已复制到 {dst_dir_path}')

    return True

def main_with_except(argv: List[str]):
    """Main process with except exceptions."""
    try:
        print("Enter main func")
        return main(argv)
    except ArgumentError as ex:
        print(f'error: check arguments error, {ex}')
        return False

if __name__ == "__main__":
    if not main_with_except(sys.argv[1:]):
        sys.exit(1)
