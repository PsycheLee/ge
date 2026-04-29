#!/usr/bin/env python3
import csv, glob

def analyze_total(csv_path, model_id):
    total = 0.0
    ops = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Model ID'] == str(model_id):
                op = row['Op Name']
                dur = float(row['Task Duration(us)'])
                ops[op] = ops.get(op, 0) + dur
                total += dur
    print(f"Model ID {model_id}: 总耗时={total:.2f}us, 算子={len(ops)}种")
    return total

csv_file = glob.glob("profiling_result/PROF_*/mindstudio_profiler_output/op_summary_*.csv")[0]
t1 = analyze_total(csv_file, 1)
t2 = analyze_total(csv_file, 2)
print(f"总体性能提升: {(t1-t2)/t1*100:.2f}%")
