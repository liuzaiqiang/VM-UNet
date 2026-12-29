"""状态注入相位旋转 | 261229_3M_04_phr_mdf_har"""
from .ops import cos, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        a,b = x.chunk(2,1)
        theta = (a*b).mean(1,keepdim=True).tanh()*.5
        delta = torch.cat([a*theta.cos()-b*theta.sin()-a,b*theta.cos()+a*theta.sin()-b],1)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
