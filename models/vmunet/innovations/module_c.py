"""SPE | 261228_3M_10_dcr_csm_spe"""
from .ops import high, mag, axis, pool, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        parent = lift(mag(high(layout(source))))
        horizontal = (mag(x-v)-mag(x-h)).sigmoid()
        proposal = horizontal*h+(1-horizontal)*v-x
        delta = proposal-lift(pool(proposal))*parent.sigmoid()
        return ref + restore(self.scale()*delta,ref)
