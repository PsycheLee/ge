#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os

PRESET_FACTOR_ROWS = {
  'ub': {
      'factor_name': 'ub',
      'op_name': 'AddLayerNorm',
      'baseline_value': '64',
      'importance_score': '0',
      'value_type': 'discrete',
      'vas': '4',
      'ub': '64',
      'outer_group_count': '1',
      'x1_gather_dim_size': '256',
      'x1_gather_dim_stride': '1',
      'x2_tensor_size': '256',
      'logical_y_size': '256',
      'indices_pattern': '0',
      'indices_pattern_name': 'seq',
      'repeat': '10',
      'store': '0',
  },
  'vas': {
      'factor_name': 'vas',
      'op_name': 'AddLayerNorm',
      'baseline_value': '4',
      'importance_score': '0',
      'value_type': 'continuous',
      'vas': '4',
      'ub': '64',
      'outer_group_count': '1',
      'x1_gather_dim_size': '256',
      'x1_gather_dim_stride': '1',
      'x2_tensor_size': '256',
      'logical_y_size': '256',
      'indices_pattern': '0',
      'indices_pattern_name': 'seq',
      'repeat': '10',
      'store': '0',
  },
}


def _sanitize_factor_name(factor_name):
  return ''.join(ch if ch.isalnum() or ch in ('_', '-') else '_' for ch in factor_name)


def _to_number(value, default=0.0):
  try:
    return float(value)
  except (TypeError, ValueError):
    return default


def _format_value(value):
  if int(value) == value:
    return str(int(value))
  return str(round(value, 4))


def _build_recommended_values(row):
  baseline = _to_number(row.get('baseline_value'), 0.0)
  value_type = row.get('value_type', 'continuous')
  if value_type == 'discrete':
    candidates = sorted({max(0.0, baseline / 2.0), baseline, baseline * 2.0})
  else:
    step = max(1.0, baseline * 0.5)
    candidates = [max(0.0, baseline - step), baseline, baseline + step]
  return [_format_value(value) for value in candidates]


def _build_experiment_rows(row):
  factor_name = row['factor_name']
  recommended_values = _build_recommended_values(row)
  ordered_values = [recommended_values[1], recommended_values[0], recommended_values[2]]
  experiment_rows = []
  for index, recommended_value in enumerate(ordered_values, start=1):
    is_baseline = recommended_value == _format_value(_to_number(row.get('baseline_value'), 0.0))
    experiment_row = {
        'factor_name': factor_name,
        'factor_role': 'main',
        'case_id': index,
        'op_name': row.get('op_name', ''),
        'baseline_value': row.get('baseline_value', ''),
        'recommended_value': recommended_value,
        'value_source': 'baseline' if is_baseline else 'heuristic',
        'control_policy': 'fixed',
        'keep_constant_fields': 'outer_group_count,x1_gather_dim_size,x1_gather_dim_stride,x2_tensor_size,logical_y_size,indices_pattern,indices_pattern_name,repeat,store',
        'observe_metric': 'vector_cycles_per_block',
        'priority': 'baseline' if is_baseline else 'high',
        'notes': 'auto generated template',
        'vas': row.get('vas', ''),
        'ub': row.get('ub', ''),
        'outer_group_count': row.get('outer_group_count', '1'),
        'x1_gather_dim_size': row.get('x1_gather_dim_size', '256'),
        'x1_gather_dim_stride': row.get('x1_gather_dim_stride', '1'),
        'x2_tensor_size': row.get('x2_tensor_size', '256'),
        'logical_y_size': row.get('logical_y_size', '256'),
        'indices_pattern': row.get('indices_pattern', '0'),
        'indices_pattern_name': row.get('indices_pattern_name', 'seq'),
        'repeat': row.get('repeat', '10'),
        'store': row.get('store', '0'),
    }
    experiment_row[factor_name] = recommended_value
    experiment_rows.append(experiment_row)
  return experiment_rows


def _write_factor_template(row, output_dir):
  factor_name = row['factor_name']
  output_path = os.path.join(output_dir, f"factor_{_sanitize_factor_name(factor_name)}_template.csv")
  with open(output_path, 'w', newline='') as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            'factor_name',
            'factor_role',
            'case_id',
            'op_name',
            'baseline_value',
            'recommended_value',
            'value_source',
            'control_policy',
            'keep_constant_fields',
            'observe_metric',
            'priority',
            'notes',
            'vas',
            'ub',
            'outer_group_count',
            'x1_gather_dim_size',
            'x1_gather_dim_stride',
            'x2_tensor_size',
            'logical_y_size',
            'indices_pattern',
            'indices_pattern_name',
            'repeat',
            'store',
        ])
    writer.writeheader()
    writer.writerows(_build_experiment_rows(row))
  return output_path


  os.makedirs(output_dir, exist_ok=True)
  generated_files = []
  with open(input_csv, newline='') as file:
    rows = list(csv.DictReader(file))
  for row in rows:
    generated_files.append(_write_factor_template(row, output_dir))
  return sorted(generated_files)


def generate_preset_factor_templates(factor_name, output_dir):
  os.makedirs(output_dir, exist_ok=True)
  preset_row = PRESET_FACTOR_ROWS[factor_name]
  return [_write_factor_template(preset_row, output_dir)]


def infer_factor_impacts(rows):
  inferred = []
  for row in rows:
    factor_name = row.get('factor_name', '').lower()
    inferred_row = {
        'factor_name': row.get('factor_name', ''),
        'likely_affected_metric': 'vector_cycles',
        'impact_direction': 'unknown',
        'confidence': 'low',
        'reason': '需要结合实际 profiling 验证。',
    }
    if 'vas' in factor_name or 'stride' in factor_name:
      inferred_row.update({
          'impact_direction': 'negative_if_increase',
          'confidence': 'medium',
          'reason': '跨度增大通常会削弱访存连续性并放大 vector 开销。',
      })
    elif 'ub' in factor_name:
      inferred_row.update({
          'impact_direction': 'negative_near_limit',
          'confidence': 'high',
          'reason': 'UB 接近上限时 tile 选择空间变小，Vector 调度更易受限。',
      })
    elif 'block' in factor_name or 'core' in factor_name:
      inferred_row.update({
          'impact_direction': 'positive_then_saturate',
          'confidence': 'medium',
          'reason': '并行度提升通常先改善吞吐，随后受其他 pipe 约束趋于饱和。',
      })
    inferred.append(inferred_row)
  return inferred


def write_factor_impacts_from_rows(rows, output_csv):
  impacts = infer_factor_impacts(rows)
  with open(output_csv, 'w', newline='') as file:
    writer = csv.DictWriter(
        file,
        fieldnames=['factor_name', 'likely_affected_metric', 'impact_direction', 'confidence', 'reason'])
    writer.writeheader()
    writer.writerows(impacts)
  return output_csv


def write_factor_impacts(input_csv, output_csv):
  with open(input_csv, newline='') as file:
    rows = list(csv.DictReader(file))
  return write_factor_impacts_from_rows(rows, output_csv)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--main-factors', required=True)
  parser.add_argument('--output-dir')
  parser.add_argument('--output')
  parser.add_argument('--infer-impact', action='store_true')
  args = parser.parse_args()

  if args.infer_impact:
    if args.main_factors in PRESET_FACTOR_ROWS:
      write_factor_impacts_from_rows([PRESET_FACTOR_ROWS[args.main_factors]], args.output)
    else:
      write_factor_impacts(args.main_factors, args.output)
    return

  if args.main_factors in PRESET_FACTOR_ROWS:
    generate_preset_factor_templates(args.main_factors, args.output_dir)
  else:
    generate_factor_templates(args.main_factors, args.output_dir)


if __name__ == '__main__':
  main()
