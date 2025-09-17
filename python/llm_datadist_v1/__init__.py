import os

try:
    from llm_datadist.status import LLMStatusCode, LLMException, Status
except ModuleNotFoundError:
    from .status import LLMStatusCode, LLMException, Status

try:
    from llm_datadist.configs import LLMClusterInfo, LLMRole, LlmConfig, LlmConfig as LLMConfig
except ModuleNotFoundError:
    from .configs import LLMClusterInfo, LLMRole, LlmConfig, LlmConfig as LLMConfig

try:
    from llm_datadist.data_type import DataType
except ModuleNotFoundError:
    from .data_type import DataType
    
try:
    from llm_datadist.v2.llm_types import KvCache, CacheDesc, CacheKey, CacheKeyByIdAndIndex, BlocksCacheKey, Placement, \
    RegisterMemStatus, LayerSynchronizer, TransferConfig, CacheTask, TransferWithCacheKeyConfig, \
    Memtype, MemInfo
except ModuleNotFoundError:
    from .llm_types import KvCache, CacheDesc, CacheKey, CacheKeyByIdAndIndex, BlocksCacheKey, Placement, \
    RegisterMemStatus, LayerSynchronizer, TransferConfig, CacheTask, TransferWithCacheKeyConfig, \
    Memtype, MemInfo

from .tensor import TensorDesc, Tensor
from .kv_cache_manager import KvCacheManager
from .llm_datadist import LLMDataDist

__all__ = [ "LLMClusterInfo", "LLMStatusCode", "LLMException",
           "LLMRole", "LlmConfig", "LLMConfig", "TensorDesc", "Tensor", "DataType", "Status",
           "KvCacheManager", "CacheDesc", "CacheKey", "CacheKeyByIdAndIndex", "KvCache",
           "BlocksCacheKey", "LLMDataDist", "Placement", "RegisterMemStatus", "LayerSynchronizer",
           "TransferConfig", "CacheTask", "TransferWithCacheKeyConfig", "Memtype", "MemInfo"]

_ENV_VAR_NAME_AUTO_USE_UC_MEMORY = 'AUTO_USE_UC_MEMORY'

if _ENV_VAR_NAME_AUTO_USE_UC_MEMORY not in os.environ:
    os.environ[_ENV_VAR_NAME_AUTO_USE_UC_MEMORY] = '0'