'''
profiler使用说明
1. 由main函数封装tiling func的GetTiling函数，编译main函数, 获取可执行文件路径
2. 将文件路径作为参数执行python文件:
    例: python3 ./profiler.py /usr/local/tiling_func/tiling_func
   *用户也可以将DEBUG级别的日志写入log文件，调用本文件中的AnalysisInfo方法解析日志信息
3. profiler以print形式输出profiling信息
'''

import os
import re
import sys
import subprocess

def GetCase(info):
    res = dict()
    pattern_getcase = r"\[([^\n]*?)\]\[INFO\]Start GetTiling\.(.*?)\[([^\n]*?)\](\[INFO\]End GetTiling\.|\[ERROR\])"
    matches = re.findall(pattern_getcase, info, re.DOTALL)
    for match in matches:
        if (match[0] == match[2]):
            op_name = match[0]
            if op_name not in res:
                res[op_name] = []
            res[op_name].append(match[1])
    return res

def GetGraph(op_name, infos):
    res = dict()
    pattern_getgraph = r"\[{}\]\[DEBUG\]Calculating the tiling data for tilingCaseId (\d*?)\.(.*?)\[{}\]\[DEBUG\]Finish calculating the tiling data for tilingCaseId (\d*?)\.".format(op_name, op_name)
    matches = re.findall(pattern_getgraph, infos, re.DOTALL)
    for match in matches:
        if (match[0] == match[2]):
            case_id = int(match[0])
            if case_id not in res:
                res[case_id] = match[1]
    return res

def PassValidCheck(op_name, infos):
    pattern_keylog = r"\[{}]\[DEBUG\]Execute DoTiling\.".format(op_name)
    if re.search(pattern_keylog, infos):
        return True
    else:
        return False


def CheckContext(op_name, infos):
    pattern_keylog = r"\[{}]\[INFO\]Start context tiling\.".format(op_name)
    if re.search(pattern_keylog, infos):
        return True
    else:
        return False

def GetInputVars(op_name, tiling_key, infos):
    input_vars = dict()
    pattern_getinput = r"\[{}\]\[DEBUG\]Start setting axis size for {}\.(.*?)\[{}\]\[DEBUG\]End setting axis size for {}\.".format(op_name, tiling_key, op_name, tiling_key)
    matches = re.findall(pattern_getinput, infos, re.DOTALL)
    initiate_info = matches[0]
    pattern_getvar = r"Initiate (.*?) to (\d*?)\."
    var_info = re.findall(pattern_getvar, initiate_info)
    for var in var_info:
        input_vars[var[0]] = int(var[1])
    return input_vars

def FindIterNum(op_name, infos):
    pattern_keylog = r"iter : (\d+?)"
    matches = re.findall(pattern_keylog, infos)
    return len(matches)

def FindSolution(info):
    pattern_keylog = r"Feasible solution"
    if re.search(pattern_keylog, info):
        return True
    else:
        return False

def ObtainErrorLog(op_name, info):
    pattern_keylog = r"\[{}\]\[WARNING\](.*?)\n".format(op_name)
    matches = re.findall(pattern_keylog, info)
    return matches[0]

def GetHardwareInfo(op_name, info):
    params = dict()
    pattern_getstatus = r"\[{}\]\[DEBUG\]Set hardware params. (.*?)\n".format(op_name)
    pattern_getparams = r"(.*?) = (\d*?)\."
    matches = re.findall(pattern_getstatus, info)
    print(matches[0])
    status = re.findall(pattern_getparams, matches[0])
    print(status)
    for item in status:
        params[item[0]] = int(item[1])
    return params

def SolutionAnalysis(op_name, tiling_key, tiling_info, tiling_res):
    tiling_data = dict()
    sim_cost = dict()
    occupy = dict()
    pattern_getsolution = r"\[{}\]\[DEBUG\]Filling tilingdata for case{}\.\n(.*?)\[{}\]\[DEBUG\]Objective value for case{} is (\d*?\.*?\d*?)\.\n".format(op_name, tiling_key, op_name, tiling_key)
    pattern_getstatus = r"\[{}\]\[DEBUG\](.*?) = (\d*?\.*?\d*?)\n".format(op_name)
    pattern_split = r"\[{}\]\[DEBUG\]Simulate the cost\.\n".format(op_name)
    matches = re.findall(pattern_getsolution, tiling_info, re.DOTALL)[0]
    split_strs = re.split(pattern_split, matches[0], re.DOTALL)
    status = re.findall(pattern_getstatus, split_strs[0])
    for item in status:
        occupy[item[0]] = float(item[1])
    status = re.findall(pattern_getstatus, split_strs[1])
    for item in status:
        sim_cost[item[0]] = float(item[1])
    pattern_res = r"\[{}\]\[DEBUG\]The output of the solver for tilingCaseId case{} is:\n(.*?)\[{}\]\[DEBUG\]The solver executed successfully\.".format(op_name, tiling_key, op_name)
    res_info = re.findall(pattern_res, tiling_info, re.DOTALL)[0]
    val_res = re.findall(pattern_getstatus, res_info)
    for item in val_res:
        tiling_data[item[0]] = int(item[1])
    tiling_res["obj"] = float(matches[1])
    tiling_res["solution"] = tiling_data
    tiling_res["occupy"] = occupy
    tiling_res["sim_cost"] = sim_cost

def FormatNumber(num, simplify = False):
    ret_num = num
    if isinstance(num, float):
        if int(num) == num:
            ret_num = int(num)
        else:
            ret_num = round(num, 2)
    if simplify:
        if (ret_num >= 1024 * 1024):
            return str(round(ret_num / 1024 / 1024, 2)) + "m"
        if (ret_num >= 1024):
            return str(round(ret_num / 1024, 2)) + "k"
    return str(ret_num)

def PrintDict(used_dict, header = [], simplify = False):
    print("------------------------------------------------")
    if (len(header) > 0):
        print("      {:<15}{:<15}".format(header[0], header[1]))
        print("------------------------------------------------")
    for key, value in used_dict.items():
        print("      {:<15}{:<15}".format(key, FormatNumber(value, simplify)))
    print("------------------------------------------------")
    print("")

def DisplayRes(tiling_res):
    print("{}: {:<20}".format("tilingCaseId", tiling_res["tilingCaseId"]))
    if tiling_res["pass_check"]:
        if "input_var" in tiling_res:
            print("input vars:")
            PrintDict(tiling_res["input_var"])
        print("hardware params:")
        PrintDict(tiling_res["hardware_param"], simplify = True)
        print("exe_iter: {:<20}".format(tiling_res["exec_iter"]))
        if tiling_res["has_solution"]:
            print("Solution:")
            PrintDict(tiling_res["solution"])
            print("Estimate:")
            PrintDict(tiling_res["sim_cost"], ["pipe", "sim_cost"])
            PrintDict(tiling_res["occupy"], ["loc", "occupy"], simplify = True)
        else:
            print("Status: {}".format(tiling_res["error_msg"]))
    else:
        print("Status: {}".format(tiling_res["error_msg"]))
    print("")

def SetEnv():
    env_dict = {}
    env_dict["SLOG_PRINT"] = os.getenv("ASCEND_SLOG_PRINT_TO_STDOUT")
    env_dict["LOG_LEVEL"] = os.getenv("ASCEND_GLOBAL_LOG_LEVEL")
    os.environ["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
    os.environ["ASCEND_GLOBAL_LOG_LEVEL"] = "0"
    return env_dict

def UnsetEnv(name, original_value):
    if original_value is None:
        del os.environ[name]
    else:
        os.environ[name] = original_value

def AnalysisInfo(info):
    case_infos = GetCase(info)
    for op_name, case_infos in case_infos.items():
        print("opname:", op_name)
        for i, case_info in enumerate(case_infos):
            print("case{}".format(i + 1))
            tiling_infos = GetGraph(op_name, case_info)
            for tiling_case, tiling_info in tiling_infos.items():
                tiling_res = {}
                tiling_res["tilingCaseId"] = tiling_case
                tiling_res["error_msg"] = ""
                tiling_res["hardware_param"] = GetHardwareInfo(op_name, tiling_info)
                if PassValidCheck(op_name, tiling_info):
                    print(tiling_info)
                    tiling_res["pass_check"] = True
                    if (CheckContext(op_name, tiling_info)):
                        tiling_res["input_var"] = GetInputVars(op_name, tiling_case, tiling_info)
                    tiling_res["exec_iter"] = FindIterNum(op_name, tiling_info)
                    tiling_res["has_solution"] = FindSolution(tiling_info)
                    if (tiling_res["has_solution"]):
                        SolutionAnalysis(op_name, tiling_case, tiling_info, tiling_res)
                    else:
                        tiling_res["error_msg"] = ObtainErrorLog(op_name, tiling_info)
                else:
                    tiling_res["pass_check"] = False
                    tiling_res["error_msg"] = ObtainErrorLog(op_name, tiling_info)
                DisplayRes(tiling_res)
            print("")

if __name__ == "__main__":
    env_dict = SetEnv()
    result = subprocess.run(sys.argv[1:], stdout=subprocess.PIPE)
    UnsetEnv("ASCEND_SLOG_PRINT_TO_STDOUT", env_dict["SLOG_PRINT"])
    UnsetEnv("ASCEND_GLOBAL_LOG_LEVEL", env_dict["LOG_LEVEL"])
    info = result.stdout.decode('utf-8')
    AnalysisInfo(info)