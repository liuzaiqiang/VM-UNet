"""状态步长局部边界梯度 | 261229_3M_27_brs_lmi_dss"""
from .ops import box, torch, Correction, forwarddiff, routes


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        h,v=forwarddiff(x)
        delta=torch.log1p(h.abs()+v.abs())*(x-box(x)).tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
