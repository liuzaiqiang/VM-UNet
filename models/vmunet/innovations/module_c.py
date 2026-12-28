"""MGR | 261228_3M_19_wre_ibf_mgr"""
from .ops import box, high, mag, phase, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, router):
        x = layout(ref)
        parts = (high(x),box(x)-box(x,5),phase(x))
        weights = router(torch.cat([mag(t) for t in parts],1)).float().softmax(1)
        delta = sum(t*w for t,w in zip(parts,weights.chunk(3,1)))
        return ref + restore(self.scale()*delta,ref)
