"""双边图上采样 | 261229_3M_19_sec_rnp_bgp"""
from .ops import high, layout, restore, Correction, graph


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        delta=graph(x,x,mode='bilateral')+.1*high(x)
        return ref + restore(self.scale()*delta,ref)
