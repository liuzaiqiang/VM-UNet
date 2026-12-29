"""Jensen-Shannon分歧 | 261229_3M_08_stk_hjs_tci"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p,q = s.softmax(1),d.softmax(1)
        m = ((p+q)/2).clamp_min(1e-8)
        js = .5*(p*(p.clamp_min(1e-8).log()-m.log())+q*(q.clamp_min(1e-8).log()-m.log())).sum(1,keepdim=True)
        delta = js*(s-d)+(1-js)*((s+d)/2-box((s+d)/2))
        return decoder+skip+restore(self.scale()*delta,decoder)
