"""重排中心偏差压缩 | 261229_3M_14_pcg_vmf_cen"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        m=(a+b+c+d)/4
        ext = torch.maximum(torch.maximum(a,b),torch.maximum(c,d))
        low = torch.minimum(torch.minimum(a,b),torch.minimum(c,d))
        delta=torch.cat([ext-m,low-m],1)
        return ref + restore(self.scale()*delta,ref)
