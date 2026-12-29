"""状态写读反向上下文 | 261229_3M_30_xbc_sdv_cms"""
from .ops import mag, Correction, forwarddiff, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        u,v=forwarddiff(x)
        g=mag(u*v).tanh()
        return B*(1+gain*routes(g)), C*(1-gain*routes(g)*.5)
