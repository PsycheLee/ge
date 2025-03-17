'''
profiler使用说明
1. 由main函数封装tiling func的GetTiling函数，编译main函数, 获取可执行文件路径
2. 输入参数：
    log文件路径(必填)
    上版profiling路径(可以是缺省值，缺失则不输出real_cost信息)
3. profiler以print形式输出profiling信息
'''

import os
import re
import csv
import sys
import numpy as np
import pandas as pd

sim_map = {
    "AIC_MTE1" : "aic_mte1_ratio",
    "AIC_MTE2" : "aic_mte2_ratio",
    "AIC_FIXPIPE" : "aic_fixpipe_ratio",
    "AIC_MAC" : "aic_mac_ratio",
    "AICORE_VEC" : "aiv_vec_ratio",
    "AIV_MTE2" : "aiv_mte2_ratio",
    "AIV_MTE3" : "aiv_mte3_ratio",
    "AIV_VEC" : "aiv_vec_ratio"
}

cycle_ref = {
    "AIC_MTE1" : "aic_total_cycles",
    "AIC_MTE2" : "aic_total_cycles",
    "AIC_FIXPIPE" : "aic_total_cycles",
    "AIC_MAC" : "aic_total_cycles",
    "AICORE_VEC" : "aiv_total_cycles",
    "AIV_MTE2" : "aiv_total_cycles",
    "AIV_MTE3" : "aiv_total_cycles",
    "AIV_VEC" : "aiv_total_cycles"
}

def GetCase(info):
    res = dict()
    pattern_getcase = r"\[([^\n]*?)\]\[INFO\]\[PROF\]Start GetTiling\.(.*?)\[([^\n]*?)\](\[INFO\]\[PROF\]End GetTiling\.|\[ERROR\])"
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
    pattern_getgraph = r"\[{}\]\[DEBUG\]\[PROF\]Calculating the tiling data for tilingCaseId (\d*?)\.(.*?)\[{}\]\[DEBUG\]\[PROF\]Finish calculating the tiling data for tilingCaseId (\d*?)\.".format(op_name, op_name)
    matches = re.findall(pattern_getgraph, infos, re.DOTALL)
    res_getgraph = r"\[{}\]\[INFO\]\[PROF\]Among the templates, tiling case (\d*?) is the bbest choice\.".format(op_name)
    result = re.findall(res_getgraph, infos, re.DOTALL)
    for match in matches:
        if (match[0] == match[2]):
            case_id = int(match[0])
            if case_id not in res:
                res[case_id] = [case_id == int(result[0]), match[1]]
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
    if len(matches) > 0:
        status = re.findall(pattern_getparams, matches[0])
        for item in status:
            params[item[0]] = int(item[1])
    return params

def SolutionAnalysis(op_name, tiling_key, tiling_info, tiling_res, df):
    tiling_data = dict()
    sim_cost = dict()
    real_cost = dict()
    occupy = dict()
    cycle_map = dict()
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
        if df is not None:
            cur_df = df.loc[df["Op Name"] == op_name]
            if (tiling_res["best_case"]):
                real_cost[item[0]] = (cur_df[sim_map[item[0]]] * cur_df[cycle_ref[item[0]]]).to_list()
    pattern_res = r"\[{}\]\[DEBUG\]The output of the solver for tilingCaseId case{} is:\n(.*?)\[{}\]\[DEBUG\]The solver executed successfully\.".format(op_name, tiling_key, op_name)
    res_info = re.findall(pattern_res, tiling_info, re.DOTALL)[0]
    val_res = re.findall(pattern_getstatus, res_info)
    for item in val_res:
        tiling_data[item[0]] = int(item[1])
    tiling_res["obj"] = float(matches[1])
    tiling_res["solution"] = tiling_data
    tiling_res["occupy"] = occupy
    tiling_res["sim_cost"] = sim_cost
    tiling_res["real_cost"] = real_cost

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

def AnalysisInfo(info, df):
    case_infos = GetCase(info)
    op_ret = dict()
    for op_name, case_infos in case_infos.items():
        input_ret = dict()
        for i, case_info in enumerate(case_infos):
            cur_input = "case{}".format(i + 1)
            tiling_infos = GetGraph(op_name, case_info)
            case_ret = dict()
            for tiling_case, tiling_infomation in tiling_infos.items():
                cur_case = "tilingCase{}".format(tiling_case)
                tiling_res = {}
                best_case, tiling_info = tiling_infomation
                tiling_res["best_case"] = best_case
                tiling_res["tilingCaseId"] = tiling_case
                tiling_res["error_msg"] = ""
                tiling_res["hardware_param"] = GetHardwareInfo(op_name, tiling_info)
                
                tiling_res["pass_check"] = True
                if (CheckContext(op_name, tiling_info)):
                    tiling_res["input_var"] = GetInputVars(op_name, tiling_case, tiling_info)
                tiling_res["exec_iter"] = FindIterNum(op_name, tiling_info)
                tiling_res["has_solution"] = FindSolution(tiling_info)
                if (tiling_res["has_solution"]):
                    SolutionAnalysis(op_name, tiling_case, tiling_info, tiling_res, df)
                else:
                    tiling_res["error_msg"] = ObtainErrorLog(op_name, tiling_info)
                case_ret[cur_case] = tiling_res
            input_ret[cur_input] = case_ret
        op_ret[op_name] = input_ret
    return op_ret

def GetDataFrame(folder_path):
    csv_path = os.path.join(folder_path, "mindstudio_profiler_output")
    for file in os.listdir(csv_path):
        if file.endswith("op_summary"):
            profiler_path = os.path.join(csv_path, file)
            data_frame = pd.read_csv(profiler_path)
            return data_frame
    return None

def OutputRes(op_ret, output_path):
    header = ["op_name", "tilingCaseId", "tilingData"]
    for pipetype in sim_map.keys():
        header += ["sim_" + pipetype, "real_" + pipetype]
    data = [header]
    for op_name, input_ret in op_ret.items():
        for cur_input, case_ret in input_ret.items():
            for cur_case, tiling_res in case_ret.items():
                if (not tiling_res["best_case"]) or (len(tiling_res["sim_cost"]) == 0)
                    or (len(tiling_res["real_cost"]) == 0):
                    continue
                for keypipe in sim_map.keys():
                    if keypipe in tiling_res["sim_cost"]:
                        break
                cur_cost = []
                for i in range(len(tiling_res["real_cost"][keypipe])):
                    col_info = [op_name, tiling_res["tilingCaseId"]]
                    tiling_info = ""
                    for key, value in tiling_res["solution"].items():
                        if len(tiling_info) > 0:
                            tiling_info += ","
                        tiling_info += "{} = {}".format(key, value)
                    col_info.append(tiling_info)
                    for pipetype in sim_map.keys():
                        if pipetype in tiling_res["sim_cost"]:
                            col_info.append(tiling_res["sim_cost"][pipetype])
                        else:
                            col_info.append(0)
                        if pipetype in tiling_res["real_cost"]:
                            col_info.append(tiling_res["real_cost"][pipetype][i])
                        else:
                            col_info.append(0)
                    data.append(col_info)
                break
            break
    with open(output_path, mode = "w") as f:
        writer = csv.writer(f)
        writer.writerows(data)

if __name__ == "__main__":
    with open('./output.txt', 'r', encoding = 'utf-8') as file:
        info = file.read()
    data_frame = GetDataFrame("./PROF")
    if info is not None:
        op_ret = AnalysisInfo(info, data_frame)
        OutputRes(op_ret, "./output.csv")