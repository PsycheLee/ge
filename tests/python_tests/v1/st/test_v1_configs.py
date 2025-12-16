import unittest
from llm_datadist_v1.configs import LlmConfig


class LlmConfigSt(unittest.TestCase):
    def setUp(self):
        print("Begin ", self._testMethodName)
        self._llm_config = LlmConfig()
    
    def tearDown(self):
        print("End ", self._testMethodName)

    def testEnableSwitchRole(self):
        self._llm_config.enable_switch_role = True
        self.assertEqual(self._llm_config.enable_switch_role, True)

    def testEnableCacheManager(self):
        self._llm_config.enable_cache_manager = True
        self.assertEqual(self._llm_config.enable_cache_manager, True)

    def testEnableRemoteCacheAccessible(self):
        self._llm_config.enable_remote_cache_accessible = True
        self.assertEqual(self._llm_config.enable_remote_cache_accessible, True)
    
    def testMemPoolCfg(self):
        self._llm_config.mem_pool_cfg = "mem_pool_cfg"
        self.assertEqual(self._llm_config.mem_pool_cfg, "mem_pool_cfg")
    
    def testHostMemPoolCfg(self):
        self._llm_config.host_mem_pool_cfg = "host_mem_pool_cfg"
        self.assertEqual(self._llm_config.host_mem_pool_cfg, "host_mem_pool_cfg")
