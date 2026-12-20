"""研究模型：双关闭直接返回原类，开启时仅改变选定特征流。"""
import torch
from torch import nn
from ..vmunet import VMUNet

class ResearchVMUNet(VMUNet):
    def __init__(self, *, use_module1, use_module2, module1_gain, module2_gain,
                 module1_window, module2_window, module1_temperature, module2_temperature, **kwargs):
        super().__init__(**kwargs)
        if use_module1:
            from .module1 import Module1
            self.module1 = nn.ModuleList([Module1(c, module1_gain, module1_window, module1_temperature)
                                          for c in reversed(self.vmunet.dims[1:])])
        if use_module2:
            from .module2 import Module2
            self.module2 = Module2(self.vmunet.final_conv.in_channels, module2_gain,
                                   module2_window, module2_temperature)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        core = self.vmunet
        x, skips = core.forward_features(x)
        if hasattr(self, "module1"):
            for i, layer in enumerate(core.layers_up):
                x = layer(x if i == 0 else self.module1[i-1](x, skips[-i]))
        else:
            x = core.forward_features_up(x, skips)
        if hasattr(self, "module2"):
            x = core.final_up(x).permute(0, 3, 1, 2)
            logits = core.final_conv(self.module2(x))
        else:
            logits = core.forward_final(x)
        return torch.sigmoid(logits) if self.num_classes == 1 else logits

def build_model(a, **kwargs):
    if not (a.use_module1 or a.use_module2):
        return VMUNet(**kwargs)
    return ResearchVMUNet(**{k: getattr(a,k) for k in (
        "use_module1","use_module2","module1_gain","module2_gain",
        "module1_window","module2_window","module1_temperature","module2_temperature")}, **kwargs)
