"""FDC | 261228_3M_17_csp_fdc_psa"""
from .ops import box, cos, spatial, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        ms,md = spatial(s),spatial(d)
        rs,rd = spatial((s-ms).abs()),spatial((d-md).abs())
        match = (s-ms)*((rd+1e-4)/(rs+1e-4)).clamp(.5,2)+md
        delta = (match-s)*(1-cos(box(s)-ms,box(d)-md).relu())
        return decoder+skip+restore(self.scale()*delta,decoder)
