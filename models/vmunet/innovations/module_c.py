"""混合差分下采样 | 261229_3M_18_tsc_hfg_bmd"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        delta=torch.cat([a-b-c+d,(a+b+c+d)/4],1)-x
        return ref + restore(self.scale()*delta,ref)
