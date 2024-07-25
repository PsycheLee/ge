#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#-------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

from abc import abstractmethod, ABC
from typing import Any, List, Tuple, Union

from llm_datadist import llm_wrapper, LLMException
from llm_datadist import metadef_wrapper
from llm_datadist.data_type import DataType, python_dtype_2_dwrapper_dtype
from llm_datadist.status import raise_if_false
from llm_datadist.utils.utils import check_isinstance
from llm_datadist.utils import log

__all__ = ['CacheDesc', 'CacheKey', 'CacheKeyByIdAndIndex', 'KvCache', 'CopyCacheParam', 'ModelRunner', 'CapacityState']
_INVALID_ID = 2 ** 64 - 1


class CacheDesc(object):
    """
    Cache描述

    Args:
        num_tensors: Cache中tensor的个数, 操作Cache时, 所有tensor会做同样的操作
        shape: tensor shape
        data_type: data type
        batch_dim_index (Optional): batch dim的index, 默认为0
        seq_len_dim_index (Optional): seq_len dim的index, 高阶API pull_kv时需要该字段判断是否能够按实际大小拉取

    Examples:
        >>> from llm_datadist import CacheDesc
        >>> tensor_num = 80
        >>> tensor_shape = [4, 256]
        >>> tensor_data_type = DataType.DT_FLOAT16
        >>> cache_desc_1 = CacheDesc(tensor_num, tensor_shape, tensor_data_type)
        >>> # 指定 batch_dim_index = 0, seq_len_dim_index = 1
        >>> cache_desc_2 = CacheDesc(tensor_num, tensor_shape, tensor_data_type, 0, 1)
    """

    def __init__(self,
                 num_tensors: int,
                 shape: Union[Tuple[int], List[int]],
                 data_type: DataType,
                 batch_dim_index: int = 0,
                 seq_len_dim_index: int = -1,
                 kv_tensor_format: str = None):
        self._wrapped_cache_desc = llm_wrapper.CacheDesc()
        self._wrapped_cache_desc.num_tensors = num_tensors
        self._wrapped_cache_desc.shape = shape
        self._wrapped_cache_desc.data_type = python_dtype_2_dwrapper_dtype.get(data_type)
        check_isinstance('batch_dim_index', batch_dim_index, int)
        check_isinstance('seq_len_dim_index', seq_len_dim_index, int)
        raise_if_false(0 <= batch_dim_index < len(shape),
                       "batch_dim_index {0} out of range, [0, {1})",
                       batch_dim_index, len(shape))
        raise_if_false(seq_len_dim_index == -1 or 0 <= seq_len_dim_index < len(shape),
                       "seq_len_dim_index {0} is invalid, should be -1 or in range [0, {1})",
                       seq_len_dim_index, len(shape))
        self._data_type = data_type
        self._batch_dim = batch_dim_index
        self._batch_size = shape[batch_dim_index]
        self._seq_len_dim_index = seq_len_dim_index
        self._size = -1
        self._kv_tensor_format = kv_tensor_format

    @property
    def num_tensors(self) -> int:
        return self._wrapped_cache_desc.num_tensors

    @property
    def shape(self):
        return self._wrapped_cache_desc.shape

    def update_dim(self, dim_index: int, dim_value: int) -> None:
        shape = self._wrapped_cache_desc.shape
        shape[dim_index] = dim_value
        self._wrapped_cache_desc.shape = shape
        self._size = -1

    @property
    def data_type(self) -> DataType:
        return self._data_type

    @property
    def batch_dim(self) -> int:
        return self._batch_dim

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def seq_len_dim_index(self) -> int:
        return self._seq_len_dim_index

    @property
    def wrapped_cache_desc(self) -> llm_wrapper.CacheDesc:
        return self._wrapped_cache_desc

    @property
    def size(self) -> int:
        if self._size == -1:
            self._size = metadef_wrapper.calc_tensor_size(self.shape, self._wrapped_cache_desc.data_type)
            if self._size < 0:
                raise LLMException(f'Failed to calc tensor size, shape = {self.shape}, data_type = {self.data_type}')
        return self._size

    @property
    def kv_tensor_format(self) -> str:
        return self._kv_tensor_format

    def __repr__(self):
        return (f'CacheDesc(num_tensors={self.num_tensors}, '
                f'shape={self.shape}, '
                f'data_type={self.data_type}, '
                f'batch_dim_index={self.batch_dim}, '
                f'seq_len_dim_index={self._seq_len_dim_index},'
                f'kv_tensor_format={self.kv_tensor_format})')


class BlocksCacheKey(object):
    """
    BlocksCacheKey, PROMPT allocate blocks cache时用于建立索引, DECODER pull_kv时作为索引传入

    Args:
        prompt_cluster_id: prompt cluster id, 用于pull_kv时需要准确填写, allocate_cache时会忽略该字段
        model_id (Optional): model id, 默认为0, 在投机等同时加载多个model的场景需要按需设置

    Raises:
        TypeError: if `prompt_cluster_id` is not int
        TypeError: if `req_id` is not int
        TypeError: if `model_id` is not int

    Example:
        >>> from llm_datadist import BlocksCacheKey
        >>> cluster_id = 1
        >>> # model_id取默认值
        >>> cache_key = BlocksCacheKey(cluster_id)
        >>> # 指定model_id
        >>> model_id = 1
        >>> cache_key_1 = BlocksCacheKey(cluster_id, model_id)
    """

    def __init__(self, prompt_cluster_id: int, model_id: int = 0):
        self._cache_key = llm_wrapper.CacheKey()
        self._cache_key.prompt_cluster_id = prompt_cluster_id
        self._cache_key.model_id = model_id
        self._cache_key.is_allocate_blocks = True
        self._cache_key.req_id = _INVALID_ID
        self._cache_key.prefix_id = _INVALID_ID

    @property
    def prompt_cluster_id(self) -> int:
        return self._cache_key.prompt_cluster_id

    @property
    def model_id(self) -> int:
        return self._cache_key.model_id

    @property
    def wrapped_cache_key(self):
        return self._cache_key

    def __repr__(self):
        return (f'BlocksCacheKey(prompt_cluster_id={self.prompt_cluster_id}, '
                f'model_id={self.model_id})')


class CacheKey(object):
    """
    CacheKey, PROMPT allocate_cache时用于建立索引, DECODER pull_cache时作为索引传入

    Args:
        prompt_cluster_id: prompt cluster id, 用于pull_kv时需要准确填写, allocate_cache时会忽略该字段
        req_id: request id
        model_id (Optional): model id, 默认为0, 在投机等同时加载多个model的场景需要按需设置

    Raises:
        TypeError: if `prompt_cluster_id` is not int
        TypeError: if `req_id` is not int
        TypeError: if `model_id` is not int

    Example:
        >>> from llm_datadist import CacheKey
        >>> cluster_id = 1
        >>> request_id = 1
        >>> # model_id取默认值
        >>> cache_key = CacheKey(cluster_id, request_id)
        >>> # 指定model_id
        >>> cache_key_1 = CacheKey(cluster_id, request_id, 2)
    """

    def __init__(self, prompt_cluster_id: int, req_id: int, model_id: int = 0, prefix_id: int = _INVALID_ID):
        self._cache_key = llm_wrapper.CacheKey()
        self._cache_key.prompt_cluster_id = prompt_cluster_id
        self._cache_key.req_id = req_id
        self._cache_key.model_id = model_id
        self._cache_key.prefix_id = prefix_id
        self._cache_key.is_allocate_blocks = False

    @property
    def wrapped_cache_key(self):
        return self._cache_key

    @property
    def prompt_cluster_id(self) -> int:
        return self._cache_key.prompt_cluster_id

    @property
    def req_id(self) -> int:
        return self._cache_key.req_id

    @property
    def prefix_id(self) -> int:
        return self._cache_key.prefix_id

    @property
    def model_id(self) -> int:
        return self._cache_key.model_id

    def __repr__(self):
        return (f'CacheKey(prompt_cluster_id={self.prompt_cluster_id}, '
                f'req_id={self.req_id}, '
                f'prefix_id={self.prefix_id}, '
                f'model_id={self.model_id})')


class CacheKeyByIdAndIndex(object):
    """
    索引Prompt中kv cache的单个batch index, 用于Decoder pull_cache时作为索引传入

    Args:
        cluster_id: kv所在的prompt的cluster_id
        cache_id: kv cache的id
        batch_index (Optional): batch index, 默认为0, 在投机等同时加载多个model的场景需要按需设置

    Raises:
        TypeError: if `prompt_cluster_id` is not int
        TypeError: if `cache_id` is not int
        TypeError: if `batch_index` is not int
    """

    def __init__(self, cluster_id: int, cache_id: int, batch_index=0):
        self._wrapped_cache_key = llm_wrapper.CacheKey()
        self._wrapped_cache_key.prompt_cluster_id = cluster_id
        self._wrapped_cache_key.prompt_cache_id = cache_id
        self._wrapped_cache_key.prompt_batch_index = batch_index
        self._wrapped_cache_key.req_id = _INVALID_ID

    @property
    def cluster_id(self) -> int:
        return self._wrapped_cache_key.prompt_cluster_id

    @property
    def cache_id(self) -> int:
        return self._wrapped_cache_key.prompt_cache_id

    @property
    def batch_index(self) -> int:
        return self._wrapped_cache_key.prompt_batch_index

    @property
    def wrapped_cache_key(self):
        return self._wrapped_cache_key

    def __repr__(self):
        return (f'CacheKeyByIdAndIndex(cluster_id={self.cluster_id}, '
                f'cache_id={self.cache_id}, '
                f'batch_index={self.batch_index})')


class KvCache(object):
    """
    Kv Cache, 由KvCacheManager.allocate_cache创建，用户不应直接构造
    """

    def __init__(self,
                 cache_id: int,
                 cache_desc: CacheDesc,
                 per_device_tensor_addrs: List[List[int]],
                 kv_cache_manager):
        self._cache_id = cache_id
        self._cache_desc = cache_desc
        self._per_device_tensor_addrs = per_device_tensor_addrs
        self._valid = True
        self._kv_cache_manager = kv_cache_manager

    @property
    def cache_id(self) -> int:
        return self._cache_id

    @property
    def cache_desc(self) -> CacheDesc:
        return self._cache_desc

    @property
    def per_device_tensor_addrs(self) -> List[List[int]]:
        return self._per_device_tensor_addrs

    def __del__(self):
        # 保底释放kv cache, 但更推荐主动通过调用kv_cache_manager.deallocate_cache来释放kv cache，而不应该遗留到此处自动释放
        if self._valid and self._kv_cache_manager.is_initialized():
            log.info('auto deallocate kv cache: %s', self.cache_id)
            self._kv_cache_manager.deallocate_cache(self)

    def __str__(self):
        return f'KvCache(cache_id = {self._cache_id}, num_devices = {len(self._per_device_tensor_addrs)})'


class CopyCacheParam(object):
    def __init__(self,
                 dst: KvCache,
                 src: KvCache,
                 dst_batch_index: int = 0,
                 src_batch_index: int = 0,
                 offset: int = 0,
                 size: int = -1):
        self._wrapped_param = llm_wrapper.CopyCacheParam()
        self._wrapped_param.dst_cache_id = dst.cache_id
        self._wrapped_param.src_cache_id = src.cache_id
        self._wrapped_param.src_batch_index = src_batch_index
        self._wrapped_param.dst_batch_index = dst_batch_index
        self._wrapped_param.offset = offset
        self._wrapped_param.size = size

    @property
    def wrapped_param(self) -> llm_wrapper.CopyCacheParam:
        return self._wrapped_param

    def __str__(self):
        return (
            f'CopyCacheParam(dst_cache_id={self._wrapped_param.dst_cache_id}, '
            f'src_cache_id={self._wrapped_param.src_cache_id}, '
            f'dst_batch_index={self._wrapped_param.dst_batch_index}, '
            f'src_batch_index={self._wrapped_param.src_batch_index}, '
            f'offset={self._wrapped_param.offset}, '
            f'size={self._wrapped_param.size})')

    def __repr__(self):
        return self.__str__()


class ModelRunner(ABC):
    """
    使用高阶API(LLMModel)时, 需要派生该类，实现run_model方法

    Examples:
        >>> from llm_datadist import ModelRunner
        >>> class MyModelRunner(ModelRunner):
        >>>     # model_executor提供目标框架的模型执行能力
        >>>     def __init__(self, model_executor):
        >>>         super().__init__()
        >>>         self._model_executor = model_executor
        >>>
        >>>     def create_kv_tensors(self, kv_cache: KvCache) -> List:
        >>>         # 实现kv_cache转换为目标框架的tensor的能力
        >>>         pass
        >>>
        >>>     def run_model(self, kv_cache: KvCache, input_tensors: List, **kwargs) -> List:
        >>>         all_inputs = input_tensors
        >>>         all_inputs.extend(self.create_kv_tensors(kv_cache))
        >>>         return model_executor.execute(all_inputs)
    """

    def __init__(self):
        pass

    @abstractmethod
    def run_model(self, kv_cache: KvCache, input_tensors: Any, **kwargs) -> List:
        """
        执行模型, 由子类实现

        Args:
            kv_cache (KvCache): 当次predict使用的KvCache
            input_tensors (Any): 模型输入, 由predict接口传入
            kwargs (Optional[Dict]): 可选输入, 由predict接口传入

        """
        raise NotImplementedError

    def on_cache_allocated(self, kv_cache: KvCache) -> None:
        pass

    def on_cache_deallocated(self, kv_cache: KvCache) -> None:
        pass


class CapacityState:
    def __init__(self,
                 is_available: bool,
                 free_tokens_num: int,
                 total_tokens_num: int) -> None:
        self.is_available = is_available
        self.free_tokens_num = free_tokens_num
        self.total_tokens_num = total_tokens_num

    def __repr__(self) -> str:
        return (f"CapacityState(is_available={self.is_available},"
                f" free_tokens_num={self.free_tokens_num},"
                f" total_tokens_num={self.total_tokens_num})")