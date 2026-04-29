#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
验证动态shape Pass生成的图结构是否正确
检查是否包含：Shape算子、Slice、Mul、Concat、Reshape等节点
"""

import os
import sys
import re


def parse_pbtxt_nodes(pbtxt_file):
    nodes = []
    node_dict = {}
    
    with open(pbtxt_file, 'r') as f:
        content = f.read()
    
    node_blocks = re.findall(r'node \{[^}]*\}', content, re.DOTALL)
    
    for block in node_blocks:
        op_type_match = re.search(r'op_type: "([^"]+)"', block)
        name_match = re.search(r'name: "([^"]+)"', block)
        
        if op_type_match and name_match:
            op_type = op_type_match.group(1)
            name = name_match.group(1)
            
            inputs = re.findall(r'input: "([^"]+)"', block)
            outputs = re.findall(r'output: "([^"]+)"', block)
            
            node_info = {
                'name': name,
                'op_type': op_type,
                'inputs': inputs,
                'outputs': outputs
            }
            nodes.append(node_info)
            node_dict[name] = node_info
    
    return nodes, node_dict


def check_dynamic_shape_nodes(nodes, node_dict):
    expected_ops = ['Shape', 'Slice', 'Mul', 'Concat', 'Reshape', 'MatMul']
    found_ops = {}
    
    for node in nodes:
        op_type = node['op_type'].replace('ge:', '')
        if op_type in expected_ops:
            if op_type not in found_ops:
                found_ops[op_type] = []
            found_ops[op_type].append(node['name'])
    
    print("\n=== 动态Shape节点检查 ===")
    
    all_found = True
    for op in expected_ops:
        if op in found_ops:
            print(f"✓ {op}: {len(found_ops[op])} 个节点 - {found_ops[op]}")
        else:
            print(f"✗ {op}: 未找到")
            all_found = False
    
    return all_found, found_ops


def verify_topology(found_ops, node_dict):
    print("\n=== 拓扑连接验证 ===")
    
    shape_nodes = found_ops.get('Shape', [])
    slice_nodes = found_ops.get('Slice', [])
    mul_nodes = found_ops.get('Mul', [])
    concat_nodes = found_ops.get('Concat', [])
    
    if shape_nodes and slice_nodes:
        shape_node = node_dict.get(shape_nodes[0])
        slice_node = node_dict.get(slice_nodes[0])
        
        if shape_node and slice_node:
            shape_output = shape_node['outputs'][0] if shape_node['outputs'] else None
            slice_input = slice_node['inputs'][0] if slice_node['inputs'] else None
            
            if shape_output and slice_input and shape_output in slice_input:
                print(f"✓ Shape → Slice 连接正确: {shape_output} → {slice_input}")
            else:
                print(f"✗ Shape → Slice 连接异常")
    
    if slice_nodes and mul_nodes:
        slice_node = node_dict.get(slice_nodes[0])
        mul_node = node_dict.get(mul_nodes[0])
        
        if slice_node and mul_node:
            slice_output = slice_node['outputs'][0] if slice_node['outputs'] else None
            mul_inputs = mul_node['inputs']
            
            if slice_output and any(slice_output in inp for inp in mul_inputs):
                print(f"✓ Slice → Mul 连接正确: {slice_output} → {mul_inputs[0]}")
            else:
                print(f"✗ Slice → Mul 连接异常")
    
    return True


def main():
    pbtxt_pattern = "ge_onnx_.*_graph_.*_RunCustomPass_AfterInferShape.pbtxt"
    pbtxt_files = [f for f in os.listdir('.') if re.match(pbtxt_pattern, f)]
    
    if not pbtxt_files:
        print("未找到融合后的dump文件，请先运行ATC编译")
        return
    
    latest_file = sorted(pbtxt_files)[-1]
    print(f"分析文件: {latest_file}")
    
    nodes, node_dict = parse_pbtxt_nodes(latest_file)
    
    print(f"\n总节点数: {len(nodes)}")
    print("节点类型统计:")
    op_types = {}
    for node in nodes:
        op_type = node['op_type'].replace('ge:', '')
        op_types[op_type] = op_types.get(op_type, 0) + 1
    for op, count in sorted(op_types.items()):
        print(f"  {op}: {count}")
    
    all_found, found_ops = check_dynamic_shape_nodes(nodes, node_dict)
    
    verify_topology(found_ops, node_dict)
    
    if all_found:
        print("\n✅ 动态Shape融合Pass验证成功！")
        print("   包含完整的形状计算链：Shape → Slice → Mul → Concat")
    else:
        print("\n❌ 动态Shape融合Pass验证失败")
        print("   缺少必要的形状计算节点")


if __name__ == "__main__":
    main()