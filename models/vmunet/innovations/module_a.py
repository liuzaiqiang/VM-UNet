"""扫描折返点抑制 | 261229_3M_05_pbi_rel_jis"""
from .ops import torch, Correction, routes


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        h,w = x.shape[-2:]
        u = torch.linspace(-1,1,w,device=x.device)[None,None,None,:]
        v = torch.linspace(-1,1,h,device=x.device)[None,None,:,None]
        delta = (u.abs()-v.abs())*torch.tanh(x) + .25*(u*v)*x.tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
