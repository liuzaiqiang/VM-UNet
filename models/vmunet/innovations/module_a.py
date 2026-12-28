"""DSS | 261228_3M_11_dss_erd_mmt"""
from .ops import box, high, mag, torch, Correction


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        local = mag(high(x))
        ratio = local/(box(local,5)+local+1e-4)
        fast,slow = x.chunk(2,1)
        delta = torch.cat([ratio*(1+fast.tanh()),-(1-ratio)*(1+slow.tanh())],1)
        row = delta.flatten(2)
        col = delta.transpose(2,3).flatten(2)
        routes = torch.stack((row,col),1)
        ordered = torch.cat((routes,routes.flip(-1)),1)
        return dts.float()+self.scale().transpose(1,2)*ordered.tanh()
