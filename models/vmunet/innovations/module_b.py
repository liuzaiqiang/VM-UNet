"""双源通道循环关联 | 261229_3M_15_rms_cca_pwp"""
from .ops import dot, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a=s.roll(1,1); b=d.roll(-1,1)
        cross = dot(s,b)-dot(d,a)
        delta = ((cross).tanh())*(a-b)
        return decoder+skip+restore(self.scale()*delta,decoder)
