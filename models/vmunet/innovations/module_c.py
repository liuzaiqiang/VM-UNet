"""矩匹配压缩 | 261229_3M_07_cfl_pdl_mmx"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d = subcells(layout(source))
        m = (a+b+c+d)/4
        var = ((a-m).square()+(b-m).square()+(c-m).square()+(d-m).square())/4
        delta = torch.cat([m.tanh(),(var+.001).sqrt()*m.sign()],1)-x
        return ref + restore(self.scale()*delta,ref)
