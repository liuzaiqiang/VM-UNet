"""状态写入-读取反比调节 | 261229_3M_03_wri_tcf_qrc"""
from .ops import box, high, mag, Correction, routes


class ModuleA(Correction):
    def forward(self, x, B, C):
        x = x.float()
        B, C = B.float(), C.float()
        gain = self.scale().mean()
        mean = box(x)
        gate = (mag(x-mean)/(mag(mean)+.01)).tanh()
        # high variation writes more; readout reciprocal
        return B*(1+gain*routes(gate)), C/(1+gain*routes(gate)*.5)
