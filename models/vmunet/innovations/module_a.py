"""有界序列跳变复位 | 261229_3M_13_csr_smt_rip"""
from .ops import mag, Correction, forwarddiff, routes


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        h,v = forwarddiff(x)
        delta = (mag(h)+mag(v))/(mag(x)+.01) * (h+v).tanh()
        delta = delta.tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
