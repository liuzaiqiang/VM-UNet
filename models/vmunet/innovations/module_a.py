"""方向序列漂移补偿 | 261229_3M_17_ahs_bcf_lcg"""
from .ops import Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        r=x-x.mean(-1,keepdim=True)
        c=x-x.mean(-2,keepdim=True)
        delta = (r*r.mean(-2,keepdim=True).tanh()+c*c.mean(-1,keepdim=True).tanh())*.5
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
