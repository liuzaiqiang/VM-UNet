"""差值总变差近端 | 261229_3M_25_gmr_dvt_cdr"""
from .ops import box, layout, restore, Correction, forwarddiff


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        r=s-d; h,v=forwarddiff(r)
        tv=(h.square()+v.square()+.001).sqrt()
        delta=r/(1+tv)-r+.25*box(r)
        return decoder+skip+restore(self.scale()*delta,decoder)
