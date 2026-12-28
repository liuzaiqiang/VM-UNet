"""BCC | 261228_3M_04_mrs_bcc_fur"""
from .ops import cos, axis, layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        def match(a,b):
            h,v = axis(b)
            w = torch.cat([cos(a,t) for t in (b,h,v)],1).softmax(1)
            return sum(u*t for u,t in zip(w.chunk(3,1),(b,h,v)))
        sd,ds = match(s,d),match(d,s)
        cycle = cos(sd-d,ds-s)
        delta = (sd-d)*(1-cycle)+(ds-s)*(1+cycle)
        return decoder+skip+restore(self.scale()*delta,decoder)
