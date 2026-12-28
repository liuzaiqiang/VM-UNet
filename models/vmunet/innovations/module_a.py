"""WRE | 261228_3M_19_wre_ibf_mgr"""
from .ops import box, high, mag, cos, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        y = sum(ys).reshape_as(x)
        weak = (box(mag(y),5)-mag(y)).relu()/(box(mag(y),5)+1e-4)
        support = cos(box(x),box(y)).relu()
        delta = weak*support*(box(y)-y+high(x).tanh())
        return (y+self.scale()*delta).flatten(2)
