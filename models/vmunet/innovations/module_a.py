"""扫描输入累积基线移除 | 261229_3M_18_tsc_hfg_bmd"""
from .ops import torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        u=x.cumsum(-1)/torch.arange(1,x.size(-1)+1,device=x.device)[None,None,None,:]
        v=x.cumsum(-2)/torch.arange(1,x.size(-2)+1,device=x.device)[None,None,:,None]
        delta=x-(u+v)/2
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
