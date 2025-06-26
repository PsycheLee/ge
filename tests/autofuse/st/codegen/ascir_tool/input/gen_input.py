import torch
import numpy as np

input0 = np.random.randn(2, 1000, 50, 63).astype(np.float32)
#input0 = np.ones((2, 1000, 50, 63), dtype=np.float32)
input0.tofile("Data_0.bin")

abs_0 = np.abs(input0)
golden = np.sum(abs_0, axis=(1, 3), keepdims=True)
golden.tofile("../output/golden.bin")