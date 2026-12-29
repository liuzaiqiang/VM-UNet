"""状态读取跨方向均衡 | 261229_3M_29_rsg_csg_map"""
from .ops import mag, Correction, forwarddiff, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        u,v=forwarddiff(x)
        g=(mag(u)-mag(v))/(mag(u)+mag(v)+.01)
        r=routes(g)
        return B*(1+gain*r), C*(1-gain*r*.75)
