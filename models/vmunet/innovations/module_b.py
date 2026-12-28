"""ERD | 261228_3M_11_dss_erd_mmt"""
from .ops import box, high, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        edge = high(s)
        region = box(d)
        confidence = cos(edge,high(d))
        delta = edge*(1-confidence.relu())+(box(s)-region)*cos(box(s),region)
        return decoder+skip+restore(self.scale()*delta,decoder)
