import torch
import torch.nn as nn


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


def convert():
    model = Model()
    model.eval()
    x = torch.randn(1, 6, 9, 9)
    y = torch.randn(1, 6, 9, 9)
    z = torch.randn(1, 6, 9, 9)
    torch.onnx.export(model, (x,y,z), "model.onnx", opset_version=11, do_constant_folding=False)


if __name__ == "__main__":
    convert()
