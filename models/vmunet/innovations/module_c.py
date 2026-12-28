"""EKT | 261228_3M_14_sde_sfs_ekt"""
from .ops import box, high, cos, pool, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        parent = layout(source)
        summary = pool(high(parent).abs())
        structure = pool(parent)-box(pool(parent))
        a,b = x.chunk(2,1)
        delta = torch.cat([summary.tanh()*structure,structure*cos(structure,b-a)],1)
        return ref + restore(self.scale()*delta,ref)
