"""子位置符号保留 | 261229_3M_23_atw_lrp_csp"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        m=(a+b+c+d)/4
        delta=torch.cat([torch.tanh(a-m)+torch.tanh(d-m),torch.tanh(b-m)+torch.tanh(c-m)],1)
        return ref + restore(self.scale()*delta,ref)
