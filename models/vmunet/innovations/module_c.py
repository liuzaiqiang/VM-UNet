"""容积守恒展开 | 261229_3M_10_sge_rkf_cev"""
from .ops import pool, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source)
        target = lift(p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).mean(1).square())
        energy = lift(pool(x.square()))
        delta = x*((target+.01)/(energy+.01)).sqrt().clamp(.5,2)-x
        return ref + restore(self.scale()*delta,ref)
