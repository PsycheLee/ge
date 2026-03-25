#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import os
import tempfile
import unittest

import vector_factor_plot


class VectorFactorPlotTest(unittest.TestCase):
  def test_build_plot_data_from_factor_directory(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      profiler_dir = os.path.join(tmp_dir, 'mindstudio_profiler_output')
      os.makedirs(profiler_dir)
      with open(os.path.join(profiler_dir, 'device_op_summary'), 'w', newline='') as file:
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
        writer.writerow(['AddLayerNorm', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '100', '200'])
        writer.writerow(['AddLayerNorm', '0.1', '0.2', '0.3', '0.4', '0.25', '0.6', '0.7', '100', '160'])

      factor_dir = os.path.join(tmp_dir, 'ub_test1')
      os.makedirs(factor_dir)
      factor_csv = os.path.join(factor_dir, 'factor_ub_template.csv')
      with open(factor_csv, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['factor_name', 'recommended_value'])
        writer.writeheader()
        writer.writerow({'factor_name': 'ub', 'recommended_value': '32'})
        writer.writerow({'factor_name': 'ub', 'recommended_value': '64'})

      plot_rows = vector_factor_plot.build_plot_rows(tmp_dir, factor_dir)

      self.assertEqual([32.0, 64.0], [row['x_value'] for row in plot_rows])
      self.assertEqual([100.0, 40.0], [row['y_value'] for row in plot_rows])

  def test_write_plot_outputs_csv_and_png(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      output_dir = os.path.join(tmp_dir, 'plots')
      plot_rows = [
          {'factor_name': 'vas', 'x_value': 4.0, 'y_value': 100.0},
          {'factor_name': 'vas', 'x_value': 8.0, 'y_value': 40.0},
      ]

      png_path, csv_path = vector_factor_plot.write_plot_outputs(plot_rows, output_dir, True)

      self.assertTrue(os.path.exists(png_path))
      self.assertTrue(os.path.exists(csv_path))


if __name__ == '__main__':
  unittest.main()
