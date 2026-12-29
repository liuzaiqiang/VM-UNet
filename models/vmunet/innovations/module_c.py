"""Haar符号细节保持 | 261229_3M_04_phr_mdf_har"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d = subcells(layout(source))
        v = torch.cat([a-d,b-c],1)
        delta = v.sign()*torch.sqrt(v.abs()+.0001)*.5
        return ref + restore(self.scale()*delta,ref)
