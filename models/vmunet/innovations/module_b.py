"""PRF | 261228_3M_03_smm_prf_mdr"""
from .ops import box, high, mag, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        agreement = cos(box(s),box(d))
        cred = lambda t: cos(t,box(t))*mag(t)/(mag(t)+mag(high(t))+1e-4)
        alpha = (cred(s)-cred(d)).tanh()
        delta = alpha*(s-d)+(1-agreement)*high((s+d)/2)
        return decoder+skip+restore(self.scale()*delta,decoder)
