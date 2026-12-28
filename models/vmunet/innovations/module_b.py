"""CSM | 261228_3M_10_dcr_csm_spe"""
from .ops import cos, spatial, layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a,b = s.chunk(2,1)
        c,e = d.chunk(2,1)
        score = spatial((a-b)*(c-e))
        swap = (-score).sigmoid()
        delta = torch.cat([swap*(b-a),swap*(a-b)],1)*(1-cos(s,d).relu())
        return decoder+skip+restore(self.scale()*delta,decoder)
