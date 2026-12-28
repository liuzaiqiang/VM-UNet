"""LFP | 261228_3M_12_gsf_snf_lfp"""
from .ops import box, cos, pool, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        low = pool(box(layout(source),5))
        a,b = x.chunk(2,1)
        drift = low-(a+b)/2
        delta = torch.cat([drift,drift*cos(a,b)],1)
        return ref + restore(self.scale()*delta,ref)
