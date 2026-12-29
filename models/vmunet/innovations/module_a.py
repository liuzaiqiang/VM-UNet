"""状态写入能量约束 | 261229_3M_19_sec_rnp_bgp"""
from .ops import box, mag, Correction, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        v=mag(x.square())
        g=(v/(box(v)+.01)).tanh()
        return B*(1-gain*routes(g)*.5), C*(1+gain*routes(1-g))
