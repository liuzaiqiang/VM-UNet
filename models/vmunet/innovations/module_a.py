"""状态读出饱和抑制 | 261229_3M_06_sbr_cot_pgr"""
from .ops import mag, Correction, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        a = mag(x)
        g = 1/(1+a)
        return B*(1+gain*routes(g)), C*(1-gain*.5*routes(1-g))
