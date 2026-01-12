import torch
import torch.nn as nn
import torch_npu
import torchair


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x, y, z):
        x_1 = torch.add(x,1)
        y_1 = torch.add(y,1)
        z_1 = torch.add(z,1)
        out = torch.cat([x_1, y_1, z_1], dim = 0)
        return torch.add(self.relu(out),1)



if __name__ == "__main__":
    model = Model()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    x = torch.randn(1, 6, 9, 9)
    y = torch.randn(1, 6, 9, 9)
    z = torch.randn(1, 6, 9, 9)
    model = torch.compile(model, backend=npu_backend)
    res = model(x, y, z)
    print(res)
