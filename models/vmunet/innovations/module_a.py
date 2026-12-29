"""扫描输入极值包络 | 261229_3M_24_pls_egs_ups"""
from .ops import F, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        mx=F.max_pool2d(x,3,1,1); mn=-F.max_pool2d(-x,3,1,1)
        delta=(mx+mn-2*x)/(mx-mn+.01)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
