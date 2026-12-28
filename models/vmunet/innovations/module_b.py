"""FCS | 261228_3M_15_fsi_fcs_crr"""
from .ops import box, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        lo,ld = box(s,5),box(d,5)
        hf = cos(s-lo,d-ld)
        lf = cos(lo,ld)
        delta = (s-lo)*(hf-lf)+(lo-ld)*(1-hf.relu())
        return decoder+skip+restore(self.scale()*delta,decoder)
