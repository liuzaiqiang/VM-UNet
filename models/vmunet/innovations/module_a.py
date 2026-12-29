"""状态写入软阈值 | 261229_3M_23_atw_lrp_csp"""
from .ops import mag, spatial, Correction, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        g=(mag(x)-spatial(mag(x))).tanh()
        return B*(1+gain*routes(g)), C*(1-gain*.5*routes(g.square()))
