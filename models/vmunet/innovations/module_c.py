"""二次曲率校正 | 261229_3M_03_wri_tcf_qrc"""
from .ops import high, axis, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        curv = h+v-2*x
        delta = -curv/(1+curv.abs()) + .25*high(curv)
        return ref + restore(self.scale()*delta,ref)
