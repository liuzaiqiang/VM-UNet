"""BSC | 261228_3M_09_bsc_hrf_drf"""
from .ops import high, mag, cos, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        a,b,c,d = [t.reshape_as(x) for t in ys]
        h,v = a-b,c-d
        axis_bias = (mag(h)-mag(v)).tanh()
        delta = (1-axis_bias)*h*cos(h,high(x))+(1+axis_bias)*v*cos(v,high(x))
        return (a+b+c+d+self.scale()*delta).flatten(2)
