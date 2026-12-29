"""邻域子像素平滑 | 261229_3M_27_brs_lmi_dss"""
from .ops import mag, axis, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v=axis(x)
        delta=(h+v)/2-x
        delta=delta/(1+mag(delta)) + .1*phase(x)
        return ref + restore(self.scale()*delta,ref)
