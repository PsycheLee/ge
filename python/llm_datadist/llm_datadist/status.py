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

from enum import Enum
from .llm_wrapper import StatusCode
from llm_datadist.utils import log


class LLMStatusCode(Enum):
    LLM_SUCCESS = int(StatusCode.kSuccess)
    LLM_FAILED = int(StatusCode.kFailed)
    LLM_PARAM_INVALID = int(StatusCode.kParamInvalid)
    LLM_WAIT_PROCESS_TIMEOUT = int(StatusCode.kLLMWaitProcessTimeOut)
    LLM_KV_CACHE_NOT_EXIST = int(StatusCode.kLLMKVCacheNotExist)
    LLM_REPEAT_REQUEST = int(StatusCode.kLLMRepeatRequest)
    LLM_REQUEST_ALREADY_COMPLETED = int(StatusCode.kLLMRequestAlreadyCompleted)
    LLM_ENGINE_FINALIZED = int(StatusCode.kLLMEngineFinalized)
    LLM_NOT_YET_LINK = int(StatusCode.kLLMNotYetLink)
    LLM_ALREADY_LINK = int(StatusCode.kAlreadyLink)
    LLM_LINK_FAILED = int(StatusCode.kLinKFailed)
    LLM_UNLINK_FAILED = int(StatusCode.kUnlinkFailed)
    LLM_NOTIFY_PROMPT_UNLINK_FAILED = int(StatusCode.kNotifyPromptUnlinkFailed)
    LLM_CLUSTER_NUM_EXCEED_LIMIT = int(StatusCode.kLLMClusterNumExceedLimit)
    LLM_PROCESSING_LINK = int(StatusCode.kProcessingLink)
    LLM_DEVICE_OUT_OF_MEMORY = int(StatusCode.kDeviceOutOfMemory)
    LLM_PREFIX_ALREADY_EXIST = int(StatusCode.kPrefixAlreadyExist)
    LLM_PREFIX_NOT_EXIST = int(StatusCode.kPrefixNotExist)
    LLM_SEQ_LENOVERLIMIT = int(StatusCode.kLLMSeqLenOverLimit)
    LLM_NO_FREE_BLOCK = int(StatusCode.kLLMNoFreeBlock)
    LLM_BLOCKS_OUT_OF_MEMORY = int(StatusCode.kLLMBlocksOutOfMemory)
    LLM_EXIST_LINK = int(StatusCode.kLLMExistLink)
    LLM_FEATURE_NOT_ENABLED = int(StatusCode.kLLMFeatureNotEnabled)
    LLM_UNKNOWN_ERROR = -1


class LLMException(RuntimeError):
    def __init__(self, *args, status_code=LLMStatusCode.LLM_SUCCESS):
        super().__init__(*args)
        self._status_code = status_code

    @property
    def status_code(self):
        """
        获取异常的错误码
        Returns:
            异常的错误码
        """
        return self._status_code


_code_2_status = {
    int(StatusCode.kSuccess): LLMStatusCode.LLM_SUCCESS,
    int(StatusCode.kFailed): LLMStatusCode.LLM_FAILED,
    int(StatusCode.kParamInvalid): LLMStatusCode.LLM_PARAM_INVALID,
    int(StatusCode.kLLMWaitProcessTimeOut): LLMStatusCode.LLM_WAIT_PROCESS_TIMEOUT,
    int(StatusCode.kLLMKVCacheNotExist): LLMStatusCode.LLM_KV_CACHE_NOT_EXIST,
    int(StatusCode.kLLMRepeatRequest): LLMStatusCode.LLM_REPEAT_REQUEST,
    int(StatusCode.kLLMRequestAlreadyCompleted): LLMStatusCode.LLM_REQUEST_ALREADY_COMPLETED,
    int(StatusCode.kLLMEngineFinalized): LLMStatusCode.LLM_ENGINE_FINALIZED,
    int(StatusCode.kLLMNotYetLink): LLMStatusCode.LLM_NOT_YET_LINK,
    int(StatusCode.kAlreadyLink): LLMStatusCode.LLM_ALREADY_LINK,
    int(StatusCode.kLinKFailed): LLMStatusCode.LLM_LINK_FAILED,
    int(StatusCode.kUnlinkFailed): LLMStatusCode.LLM_UNLINK_FAILED,
    int(StatusCode.kNotifyPromptUnlinkFailed): LLMStatusCode.LLM_NOTIFY_PROMPT_UNLINK_FAILED,
    int(StatusCode.kLLMClusterNumExceedLimit): LLMStatusCode.LLM_CLUSTER_NUM_EXCEED_LIMIT,
    int(StatusCode.kProcessingLink): LLMStatusCode.LLM_PROCESSING_LINK,
    int(StatusCode.kDeviceOutOfMemory): LLMStatusCode.LLM_DEVICE_OUT_OF_MEMORY,
    int(StatusCode.kPrefixAlreadyExist): LLMStatusCode.LLM_PREFIX_ALREADY_EXIST,
    int(StatusCode.kPrefixNotExist): LLMStatusCode.LLM_PREFIX_NOT_EXIST,
    int(StatusCode.kLLMSeqLenOverLimit): LLMStatusCode.LLM_SEQ_LENOVERLIMIT,
    int(StatusCode.kLLMNoFreeBlock): LLMStatusCode.LLM_NO_FREE_BLOCK,
    int(StatusCode.kLLMBlocksOutOfMemory): LLMStatusCode.LLM_BLOCKS_OUT_OF_MEMORY,
    int(StatusCode.kLLMExistLink): LLMStatusCode.LLM_EXIST_LINK,
    int(StatusCode.kLLMFeatureNotEnabled): LLMStatusCode.LLM_FEATURE_NOT_ENABLED,
}


class Status():
    def __init__(self, status):
        self._status_code = status

    def is_ok(self):
        """
        是否成功
        Returns:
            是否成功
        """
        return self._status_code == LLMStatusCode.LLM_SUCCESS

    @property
    def status_code(self):
        """
        获取错误码
        Returns:
            错误码
        """
        return self._status_code


def code_2_status(status):
    return _code_2_status[status] if status in _code_2_status else LLMStatusCode.LLM_UNKNOWN_ERROR


def handle_llm_status(status, func_name, other_info):
    if status != int(StatusCode.kSuccess):
        raise LLMException(f"{func_name} failed, error code is {code_2_status(status)}, {other_info}.",
                           status_code=code_2_status(status))


def raise_if_false(pred, fmt, *args, status_code=LLMStatusCode.LLM_PARAM_INVALID, **kwargs):
    if not pred:
        error_msg = fmt.format(*args, **kwargs)
        log.error(error_msg)
        raise LLMException(error_msg, status_code=status_code)


def raise_if_true(pred, fmt, *args, status_code=LLMStatusCode.LLM_PARAM_INVALID, **kwargs):
    if pred:
        error_msg = fmt.format(*args, **kwargs)
        log.error(error_msg)
        raise LLMException(error_msg, status_code=status_code)
