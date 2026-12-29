"""状态输入组能量均衡 | 261229_3M_28_pns_qrt_cmt"""
from .ops import spatial, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        a,b=x.chunk(2,1)
        u=spatial(a.square())+.01;v=spatial(b.square())+.01
        r=(u/v).pow(.25).clamp(.5,2)
        delta=torch.cat([a/r-a,b*r-b],1)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
