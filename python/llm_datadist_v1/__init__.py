import os

try:
    from llm_datadist.status import LLMStatusCode, LLMException, Status
    from llm_datadist.configs import LLMReq, LLMClusterInfo, LLMRole, LlmConfig, ModelConfig, LlmConfig as LLMConfig
    from llm_datadist.data_type import DataType
    from llm_datadist.v2.llm_types import KvCache, CacheDesc, CacheKey, CacheKeyByIdAndIndex, ModelRunner, BlocksCacheKey, Placement, \
    RegisterMemStatus, LayerSynchronizer, TransferConfig, CacheTask, TransferWithCacheKeyConfig, \
    Memtype, MemInfo
except ModuleNotFoundError:
    from .status import LLMStatusCode, LLMException, Status
    from .configs import LLMReq, LLMClusterInfo, LLMRole, LlmConfig, ModelConfig, LlmConfig as LLMConfig
    from .data_type import DataType
    from .llm_types import KvCache, CacheDesc, CacheKey, CacheKeyByIdAndIndex, ModelRunner, BlocksCacheKey, Placement, \
    RegisterMemStatus, LayerSynchronizer, TransferConfig, CacheTask, TransferWithCacheKeyConfig, \
    Memtype, MemInfo

from .tensor import TensorDesc, Tensor
from .kv_cache_manager import KvCacheManager
from .llm_datadist import LLMDataDist
from .llm_engine import LLMEngine


__all__ = ["LLMReq", "LLMClusterInfo", "LLMEngine", "LLMStatusCode", "LLMException",
           "LLMRole", "LlmConfig", "LLMConfig", "ModelConfig", "TensorDesc", "Tensor", "DataType", "Status",
           "KvCacheManager", "CacheDesc", "CacheKey", "CacheKeyByIdAndIndex", "KvCache",
           "ModelRunner", "BlocksCacheKey", "LLMDataDist", "Placement", "RegisterMemStatus", "LayerSynchronizer",
           "TransferConfig", "CacheTask", "TransferWithCacheKeyConfig", "Memtype", "MemInfo"]

_ENV_VAR_NAME_AUTO_USE_UC_MEMORY = 'AUTO_USE_UC_MEMORY'

if _ENV_VAR_NAME_AUTO_USE_UC_MEMORY not in os.environ:
    os.environ[_ENV_VAR_NAME_AUTO_USE_UC_MEMORY] = '0'