"""压缩后对比矩输运 | 261229_3M_28_pns_qrt_cmt"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        k=(a*b+c*d-a*c-b*d).tanh()
        delta=torch.cat([k,-k],1)+.1*x
        return ref + restore(self.scale()*delta,ref)
