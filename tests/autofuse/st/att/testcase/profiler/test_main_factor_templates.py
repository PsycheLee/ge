#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import os
import tempfile
import unittest

import profiler


class ProfilerHelpersTest(unittest.TestCase):
  def test_load_op_summary_builds_vector_metrics(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      profiler_dir = os.path.join(tmp_dir, 'mindstudio_profiler_output')
      os.makedirs(profiler_dir)
      csv_path = os.path.join(profiler_dir, 'device_op_summary')
      with open(csv_path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            'op_name',
            'aic_mte1_ratio',
            'aic_mte2_ratio',
            'aic_fixpipe_ratio',
            'aic_mac_ratio',
            'aiv_vec_ratio',
            'aiv_mte2_ratio',
            'aiv_mte3_ratio',
            'aic_total_cycles',
            'aiv_total_cycles',
        ])
        writer.writerow([
            'AddLayerNorm',
            '0.1',
            '0.2',
            '0.3',
            '0.4',
            '0.5',
            '0.6',
            '0.7',
            '100',
            '200',
        ])

      data_frame = profiler.load_op_summary(tmp_dir)
      rows = profiler.build_metric_columns(data_frame['AddLayerNorm'])

      self.assertEqual(1, len(rows))
      self.assertEqual('AddLayerNorm', rows[0]['op_name'])
      self.assertAlmostEqual(100.0, rows[0]['AIV_VEC_cycles'])
      self.assertAlmostEqual(100.0, rows[0]['AICORE_VEC_cycles'])
      self.assertAlmostEqual(120.0, rows[0]['AIV_MTE2_cycles'])
      self.assertAlmostEqual(140.0, rows[0]['AIV_MTE3_cycles'])


class MainFactorTemplatesTest(unittest.TestCase):
  def test_generate_template_creates_preset_csv_for_single_factor(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      output_dir = os.path.join(tmp_dir, 'ub_test1')

      import main_factor_templates
      generated_files = main_factor_templates.generate_preset_factor_templates('ub', output_dir)

      self.assertEqual([os.path.join(output_dir, 'factor_ub_template.csv')], generated_files)

      with open(os.path.join(output_dir, 'factor_ub_template.csv'), newline='') as file:
        rows = list(csv.DictReader(file))
      self.assertEqual(3, len(rows))
      self.assertEqual(['baseline', 'high', 'high'], [row['priority'] for row in rows])
      self.assertEqual(['64', '32', '128'], [row['ub'] for row in rows])
      self.assertEqual(['4', '4', '4'], [row['vas'] for row in rows])
      self.assertEqual(['1', '1', '1'], [row['outer_group_count'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['x1_gather_dim_size'] for row in rows])
      self.assertEqual(['1', '1', '1'], [row['x1_gather_dim_stride'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['x2_tensor_size'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['logical_y_size'] for row in rows])
      self.assertEqual(['0', '0', '0'], [row['indices_pattern'] for row in rows])
      self.assertEqual(['seq', 'seq', 'seq'], [row['indices_pattern_name'] for row in rows])
      self.assertEqual(['10', '10', '10'], [row['repeat'] for row in rows])
      self.assertEqual(['0', '0', '0'], [row['store'] for row in rows])
      self.assertTrue(all(row['factor_name'] == 'ub' for row in rows))
      self.assertTrue(all(row['control_policy'] == 'fixed' for row in rows))

  def test_generate_template_keeps_vas_variable_for_vas_factor(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      output_dir = os.path.join(tmp_dir, 'vas_test1')

      import main_factor_templates
      main_factor_templates.generate_preset_factor_templates('vas', output_dir)

      with open(os.path.join(output_dir, 'factor_vas_template.csv'), newline='') as file:
        rows = list(csv.DictReader(file))

      self.assertEqual(['4', '2', '6'], [row['vas'] for row in rows])
      self.assertEqual(['64', '64', '64'], [row['ub'] for row in rows])
      self.assertEqual(['1', '1', '1'], [row['outer_group_count'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['x1_gather_dim_size'] for row in rows])
      self.assertEqual(['1', '1', '1'], [row['x1_gather_dim_stride'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['x2_tensor_size'] for row in rows])
      self.assertEqual(['256', '256', '256'], [row['logical_y_size'] for row in rows])
      self.assertEqual(['0', '0', '0'], [row['indices_pattern'] for row in rows])
      self.assertEqual(['seq', 'seq', 'seq'], [row['indices_pattern_name'] for row in rows])
      self.assertEqual(['10', '10', '10'], [row['repeat'] for row in rows])
      self.assertEqual(['0', '0', '0'], [row['store'] for row in rows])

  def test_infer_factor_impacts_returns_rule_based_rows(self):
    import main_factor_templates

    rows = main_factor_templates.infer_factor_impacts([
        {'factor_name': 'vas'},
        {'factor_name': 'ub_size'},
        {'factor_name': 'mystery_factor'},
    ])

    self.assertEqual('vector_cycles', rows[0]['likely_affected_metric'])
    self.assertEqual('negative_if_increase', rows[0]['impact_direction'])
    self.assertEqual('high', rows[1]['confidence'])
    self.assertEqual('unknown', rows[2]['impact_direction'])


if __name__ == '__main__':
  unittest.main()
