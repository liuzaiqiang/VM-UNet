"""状态尾部峰度控制 | 261229_3M_08_stk_hjs_tci"""
from .ops import box, Correction, routes


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        v = box(x.square())+.01
        delta = (box(x.pow(4))/(v*v)-3).tanh() * x.tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
