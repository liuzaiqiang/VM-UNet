"""守恒通量扫描输入 | 261229_3M_07_cfl_pdl_mmx"""
from .ops import Correction, graph


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        delta = graph(x,x,mode='flux')
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
