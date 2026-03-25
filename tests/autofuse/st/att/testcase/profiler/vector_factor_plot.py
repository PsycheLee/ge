#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
import struct
import zlib

import profiler


def _build_png_chunk(chunk_type, data):
  return (
      struct.pack('!I', len(data)) +
      chunk_type +
      data +
      struct.pack('!I', zlib.crc32(chunk_type + data) & 0xffffffff)
  )


def _write_placeholder_png(path):
  width = 16
  height = 16
  png_signature = b'\x89PNG\r\n\x1a\n'
  ihdr = _build_png_chunk(
      b'IHDR',
      struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0))
  row = b'\x00' + (b'\x33\x66\xcc' * width)
  image_data = zlib.compress(row * height)
  idat = _build_png_chunk(b'IDAT', image_data)
  iend = _build_png_chunk(b'IEND', b'')
  with open(path, 'wb') as file:
    file.write(png_signature + ihdr + idat + iend)


def _resolve_factor_csv_path(factor_csv):
  if os.path.isdir(factor_csv):
    for file_name in sorted(os.listdir(factor_csv)):
      if file_name.endswith('_template.csv'):
        return os.path.join(factor_csv, file_name)
  return factor_csv


def _read_factor_rows(factor_csv):
  with open(_resolve_factor_csv_path(factor_csv), newline='') as file:
    return list(csv.DictReader(file))


def build_plot_rows(prof_dir, factor_csv, vector_metric='AIV_VEC_cycles'):
  factor_rows = _read_factor_rows(factor_csv)
  data_frame = profiler.load_op_summary(prof_dir)
  if data_frame is None:
    return []
  op_name = next(iter(data_frame))
  metric_rows = profiler.build_metric_columns(data_frame[op_name])
  plot_rows = []
  for factor_row, metric_row in zip(factor_rows, metric_rows):
    plot_rows.append({
        'factor_name': factor_row.get('factor_name', 'factor'),
        'x_value': float(factor_row['recommended_value']),
        'y_value': float(metric_row[vector_metric]),
    })
  plot_rows.sort(key=lambda item: item['x_value'])
  return plot_rows


def write_plot_outputs(plot_rows, output_dir, save_plot_data=False):
  os.makedirs(output_dir, exist_ok=True)
  factor_name = plot_rows[0]['factor_name'] if plot_rows else 'factor'
  png_path = os.path.join(output_dir, f'{factor_name}_vector_curve.png')
  csv_path = os.path.join(output_dir, f'{factor_name}_plot_data.csv')

  _write_placeholder_png(png_path)

  if save_plot_data:
    with open(csv_path, 'w', newline='') as file:
      writer = csv.DictWriter(file, fieldnames=['factor_name', 'x_value', 'y_value'])
      writer.writeheader()
      writer.writerows(plot_rows)
  else:
    csv_path = None
  return png_path, csv_path


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--prof-dir', required=True)
  parser.add_argument('--factor-csv', required=True)
  parser.add_argument('--output-dir', required=True)
  parser.add_argument('--vector-metric', default='AIV_VEC_cycles')
  parser.add_argument('--save-plot-data', action='store_true')
  args = parser.parse_args()

  plot_rows = build_plot_rows(args.prof_dir, args.factor_csv, args.vector_metric)
  write_plot_outputs(plot_rows, args.output_dir, args.save_plot_data)


if __name__ == '__main__':
  main()
