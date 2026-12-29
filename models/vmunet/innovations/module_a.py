"""混合偏导状态输入 | 261229_3M_09_xdr_pco_lps"""
from .ops import Correction, forwarddiff


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        u,v = forwarddiff(x)
        _,mixed = forwarddiff(u)
        delta = mixed.tanh()*(1+(u*v).tanh())
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
