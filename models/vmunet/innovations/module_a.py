"""GSS | 261228_3M_06_gss_srs_prr"""
from .ops import box, high, cos, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        a,b = x.chunk(2,1)
        shared = box((a+b)/2)
        gate = cos(a-b,shared)
        delta = torch.cat([gate*(shared-a),high(b)+(1-gate)*(box(a)-box(b))],1)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
