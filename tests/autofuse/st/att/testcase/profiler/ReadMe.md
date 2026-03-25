profiler使用说明
1. 由main函数封装tiling func的GetTiling函数，编译main函数, 获取可执行文件路径
2. 输入参数：
   --log_path: tiling log文件路径(必填)
   --summary_path: 上版profiling路径(可以是缺省值，缺失则不输出real_cost信息)
example:
   python3 profiler.py --log_path=./tiling.log
   python3 profiler.py --log_path=./rec.log --summary_path=./summary.csv
3. profiler以print形式输出profiling信息，也以output.csv形式输出表格

主因素扩展工具：
1. 直接生成单个主因素的预置控制变量模板目录：
   python3 main_factor_templates.py --main-factors=ub --output-dir=./ub_test1
   python3 main_factor_templates.py --main-factors=vas --output-dir=./vas_test1
   当前预置模板的实验字段已对齐 `profiling_with_params.csv`：`outer_group_count`、`x1_gather_dim_size`、`x1_gather_dim_stride`、`x2_tensor_size`、`logical_y_size`、`indices_pattern`、`indices_pattern_name`、`vas`、`ub`、`repeat`、`store`
2. 生成主因素变化时的Vector性能曲线：
   python3 vector_factor_plot.py --prof-dir=./PROF --factor-csv=./ub_test1 --output-dir=./plots --save-plot-data
3. 若需要从自定义主因素结果CSV生成模板，仍可传入CSV路径：
   python3 main_factor_templates.py --main-factors=./main_factors.csv --output-dir=./factor_templates
4. 若需要主因素影响推测：
   python3 main_factor_templates.py --main-factors=ub --infer-impact --output=./ub_impact.csv
