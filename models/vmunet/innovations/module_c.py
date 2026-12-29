"""分辨率残差斜坡 | 261229_3M_24_pls_egs_ups"""
from .ops import lift, layout, restore, torch, Correction, forwarddiff


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p=layout(source); a,b=p.chunk(2,1)
        u,v=forwarddiff((a+b)/2)
        yy=(torch.arange(x.size(2),device=x.device)[None,None,:,None]%2)-.5
        xx=(torch.arange(x.size(3),device=x.device)[None,None,None,:]%2)-.5
        delta=lift(u)*xx+lift(v)*yy+.1*(lift((a+b)/2)-x)
        return ref + restore(self.scale()*delta,ref)
