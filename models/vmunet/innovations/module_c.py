"""局部梯度协方差 | 261229_3M_17_ahs_bcf_lcg"""
from .ops import box, layout, restore, Correction, forwarddiff


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        u,v=forwarddiff(x)
        co=box(u*v)
        delta=co.tanh()*(u+v)
        return ref + restore(self.scale()*delta,ref)
