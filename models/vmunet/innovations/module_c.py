"""像素块接缝修复 | 261229_3M_05_pbi_rel_jis"""
from .ops import high, axis, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        yy = torch.arange(x.size(2),device=x.device)[None,None,:,None]%2
        xx = torch.arange(x.size(3),device=x.device)[None,None,None,:]%2
        delta = ((2*yy-1)*(v-x)+(2*xx-1)*(h-x))*.5 + .2*high(x)
        return ref + restore(self.scale()*delta,ref)
