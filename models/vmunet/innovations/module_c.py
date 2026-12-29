"""对角压缩校准 | 261229_3M_20_ctc_lsh_cmc"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        delta=torch.cat([(a+d)/2,(b+c)/2],1)-x
        return ref + restore(self.scale()*delta,ref)
