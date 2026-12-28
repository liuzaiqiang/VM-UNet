"""CSP | 261228_3M_17_csp_fdc_psa"""
from .ops import box, high, mag, cos, spatial, torch, Correction


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        center = spatial(x)
        scale = spatial((x-center).abs())
        surprise = (x-center)/(scale+1e-4)
        delta = surprise.tanh()*cos(x,box(x))-center.tanh()*mag(high(x)).tanh()
        row = delta.flatten(2)
        col = delta.transpose(2,3).flatten(2)
        routes = torch.stack((row,col),1)
        ordered = torch.cat((routes,routes.flip(-1)),1)
        return dts.float()+self.scale().transpose(1,2)*ordered.tanh()
