"""多相梯度重建 | 261229_3M_06_sbr_cot_pgr"""
from .ops import mag, axis, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source)
        h,v = axis(p)
        g = lift((mag(p-h)-mag(p-v)).tanh())
        a,b = axis(x)
        delta = g*(a-x) + (1-g.abs())*(b-x)
        return ref + restore(self.scale()*delta,ref)
