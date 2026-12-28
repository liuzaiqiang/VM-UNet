"""DRF | 261228_3M_09_bsc_hrf_drf"""
from .ops import box, high, mag, axis, lift, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        parent = lift(mag(layout(source)))
        logits = torch.cat([-mag(h-v),mag(high(x))-parent,parent-mag(x)],1)
        p,q,r = logits.softmax(1).chunk(3,1)
        delta = p*((h+v)/2-x)+q*(box(x)-x)+r*(box(x,7)-x)
        return ref + restore(self.scale()*delta,ref)
