"""符号边缘步长 | 261229_3M_02_szt_sga_dap"""
from .ops import axis, Correction, routes


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        h,v = axis(x)
        delta = (x*h).tanh()-(x*v).tanh()+.25*(x*h+x*v).tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
