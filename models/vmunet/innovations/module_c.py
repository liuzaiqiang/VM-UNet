"""多相自适应幅度 | 261229_3M_29_rsg_csg_map"""
from .ops import lift, layout, restore, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(x)
        v=(a.square()+b.square()+c.square()+d.square())/4
        m=(a+b+c+d)/4
        delta=lift((v+.01).sqrt()*m.tanh())-x
        return ref + restore(self.scale()*delta,ref)
