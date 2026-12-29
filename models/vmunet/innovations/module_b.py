"""三角共识融合 | 261229_3M_03_wri_tcf_qrc"""
from .ops import box, dot, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        c = box((s+d)/2)
        t = dot(s-c,d-c)/(dot(s-c,s-c)+dot(d-c,d-c)+.001)
        delta = (c-(s+d)/2)*t + (s-d)*(1-2*t.abs())
        return decoder+skip+restore(self.scale()*delta,decoder)
