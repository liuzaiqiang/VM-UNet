"""指数证据冲突 | 261229_3M_12_mws_esc_pdc"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a = s.abs().tanh()
        b = d.abs().tanh()
        conflict = a*b*(s*d<0)
        delta = -conflict*(s+d) + (1-conflict)*(a-b)*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
