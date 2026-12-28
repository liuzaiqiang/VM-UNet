"""SPR | 261228_3M_08_pss_rcf_spr"""
from .ops import high, mag, spatial, lift, phase, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        bias = spatial(F.pixel_unshuffle(x,2))
        bias = F.pixel_shuffle(bias.expand(-1,-1,x.size(2)//2,x.size(3)//2).contiguous(),2)
        confidence = lift(mag(high(layout(source)))).tanh()
        delta = phase(x)*confidence-phase(bias)*(1-confidence)
        return ref + restore(self.scale()*delta,ref)
