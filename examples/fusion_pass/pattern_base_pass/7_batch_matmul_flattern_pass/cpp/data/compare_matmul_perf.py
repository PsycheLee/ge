#!/usr/bin/env python3
import csv, glob

def analyze_matmul_perf(csv_path, model_id, model_name):
    total, count, op_name = 0.0, 0, None
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Model ID'] == str(model_id):
                if model_id == 1 and 'matmul' in row['Op Name'].lower():
                    total += float(row['Task Duration(us)'])
                    count += 1
                    op_name = row['Op Name']
                elif model_id == 2 and 'MatMul' in row['Op Name']:
                    total += float(row['Task Duration(us)'])
                    count += 1
                    op_name = row['Op Name']
    print(f"{model_name}: {op_name}, {total:.2f}us, avg={total/count:.2f}us")
    return total

csv_file = glob.glob("profiling_result/PROF_*/mindstudio_profiler_output/op_summary_*.csv")[0]
t1 = analyze_matmul_perf(csv_file, 1, "禁用融合")
t2 = analyze_matmul_perf(csv_file, 2, "启用融合")
print(f"核心算子性能提升: {(t1-t2)/t1*100:.2f}%")
