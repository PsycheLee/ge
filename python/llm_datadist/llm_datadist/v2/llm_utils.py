#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

from typing import Dict, List, Union, Tuple
from llm_datadist.utils import log
from llm_datadist.configs import LLMReq
from llm_datadist.status import LLMException, LLMStatusCode, raise_if_false
from llm_datadist.data_type import DataType, python_dtype_2_dwrapper_dtype
from llm_datadist.v2.llm_types import CacheDesc, KvCache, CacheKey, CacheKeyByIdAndIndex, BlocksCacheKey, Placement
from llm_datadist import llm_wrapper

# UINT64_MAX
_INVALID_ID = 2 ** 64 - 1
_MAX_DISPLAYED_REQ_ID_COUNT = 8


def clone_cache_desc(cache_desc: CacheDesc) -> CacheDesc:
    return CacheDesc(cache_desc.num_tensors,
                     cache_desc.shape[:],
                     cache_desc.data_type,
                     cache_desc.placement,
                     cache_desc.batch_dim,
                     cache_desc.seq_len_dim_index,
                     cache_desc.kv_tensor_format)


def verify_cache_shape(shape: List[int]) -> None:
    raise_if_false(len(shape) > 0, "scalar is not supported")
    raise_if_false(0 not in shape, f'empty dimension is not supported, shape = {shape}')
    for dim in shape:
        if dim < -1:
            raise LLMException(f"dim {dim} is not supported, shape = {shape}")


def to_data_type(data_type_str: str) -> DataType:
    for dtype in DataType:
        if str(dtype.value) == data_type_str:
            return dtype
    raise LLMException(f'unsupported dtype: {data_type_str}', status_code=LLMStatusCode.LLM_PARAM_INVALID)


def is_invalid_id(req_id_or_prefix_id: int) -> bool:
    return (req_id_or_prefix_id < 0) or (req_id_or_prefix_id == _INVALID_ID)


def is_valid_id(req_id_or_prefix_id: int) -> bool:
    return not is_invalid_id(req_id_or_prefix_id)


def calc_tensor_size(shape: List[int], data_type: DataType) -> int:
    ge_data_type = python_dtype_2_dwrapper_dtype.get(data_type)
    tensor_size = llm_wrapper.calc_tensor_size(shape, ge_data_type)
    raise_if_false(tensor_size >= 0,
                   'Failed to calc tensor size, shape = {0}, data_type = {1}', shape, data_type)
    return tensor_size


class CacheDescParser(object):
    @staticmethod
    def parse_by_options(options: Dict[str, str]) -> CacheDesc:
        raise_if_false('llm.RefInputShapes' in options, 'llm.RefInputShapes not set')
        kv_shape_str = options['llm.RefInputShapes']
        kv_shapes = kv_shape_str.split(';')
        raise_if_false(len(set(kv_shapes)) == 1,
                       f'zero or multiple different shapes is not supported, llm.RefInputShapes = {kv_shapes}')

        raise_if_false('llm.RefInputDtypes' in options, 'llm.RefInputDtypes not set')
        kv_data_type_str = options['llm.RefInputDtypes']
        kv_data_types = kv_data_type_str.split(';')
        raise_if_false(len(set(kv_data_types)) == 1,
                       f'zero or multiple different data types is not supported, llm.RefInputDtypes = {kv_data_types}')
        raise_if_false(len(kv_shapes) == len(kv_data_types),
                       f'kv_shapes num ({len(kv_shapes)}) mismatches that of kv_data_type ({len(kv_data_types)})')
        kv_shape = list((int(dim) for dim in kv_shapes[0].split(',')))
        verify_cache_shape(kv_shape)
        if 'llm.RefInputSeqLenDimIndex' in options:
            seq_len_dim_index = int(options['llm.RefInputSeqLenDimIndex'])
            log.info(f'get seq_len_dim_index from option, value = {seq_len_dim_index}')
            raise_if_false(0 <= seq_len_dim_index < len(kv_shape),
                           f'seq_len_dim_index ({seq_len_dim_index}) out of range, kv_shape = {kv_shape}')
        elif -1 in kv_shape[1:]:
            raise_if_false(kv_shape[1:].count(-1) == 1,
                           f'can only have one dynamic dim apart from batch_dim(0), '
                           f'but got {kv_shape[1:].count(-1)}, shape = {kv_shape}')
            seq_len_dim_index = kv_shape[1:].index(-1) + 1
            log.info(f'seq_len_dim_index inferred by shape, value = {seq_len_dim_index}')
        else:
            seq_len_dim_index = -1
            log.info(f'llm.RefInputSeqLenDimIndex not set and can not infer by shape,'
                     f'seq_len_dim_index = {seq_len_dim_index}')
        kv_tensor_format = options.get("llm.kvTensorFormat", None)
        kv_data_type = to_data_type(kv_data_types[0])
        cache_desc = CacheDesc(len(kv_shapes), kv_shape, kv_data_type, Placement.DEVICE, 0, seq_len_dim_index,
                               kv_tensor_format)
        log.info(f'parse cache_desc from option, value = {cache_desc}')
        return cache_desc


def build_npu_tensors(kv_cache: KvCache, device_index: int = 0) -> List[int]:
    return llm_wrapper.build_npu_tensors(kv_cache.cache_desc.shape,
                                         kv_cache.cache_desc.data_type.value,
                                         kv_cache.cache_desc.size,
                                         kv_cache.per_device_tensor_addrs[device_index])


def get_req_desc(llm_reqs: Union[List[LLMReq], Tuple[LLMReq]]):
    req_ids = [-1 if req.req_id == _INVALID_ID else req.req_id for req in llm_reqs]
    req_desc = str(req_ids) if len(req_ids) < _MAX_DISPLAYED_REQ_ID_COUNT else \
        (str(req_ids[:_MAX_DISPLAYED_REQ_ID_COUNT]) + ", ...")
    return "req_ids=" + req_desc


def pack_cache_desc(cache_desc: CacheDesc) -> Tuple[int, int, int, List[int], int, int]:
    return (cache_desc.num_tensors, cache_desc.data_type.value, cache_desc.seq_len_dim_index, cache_desc.shape,
            cache_desc.placement.value, cache_desc._is_blocks)


def pack_cache_key(cache_key: CacheKey) -> Tuple[int, int, int, int, int, int, bool]:
    return cache_key.prompt_cluster_id, -1, 0, cache_key.req_id, cache_key.prefix_id, cache_key.model_id, False


def pack_cache_key_by_id(cache_key: CacheKeyByIdAndIndex) -> Tuple[int, int, int, int, int, int, bool]:
    return cache_key.cluster_id, cache_key.cache_id, cache_key.batch_index, _INVALID_ID, _INVALID_ID, 0, False


def pack_block_cache_key(cache_key: BlocksCacheKey) -> Tuple[int, int, int, int, int, int, bool]:
    return cache_key.prompt_cluster_id, -1, 0, _INVALID_ID, _INVALID_ID, cache_key.model_id, True
