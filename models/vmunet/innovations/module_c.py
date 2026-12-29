"""多相反差压缩 | 261229_3M_12_mws_esc_pdc"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d = subcells(layout(source))
        h = a-b+c-d
        v = a+b-c-d
        delta = torch.cat([h/(1+h.abs()),v/(1+v.abs())],1)
        return ref + restore(self.scale()*delta,ref)
