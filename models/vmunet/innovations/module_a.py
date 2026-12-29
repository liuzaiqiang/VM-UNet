"""状态输入局部偏度 | 261229_3M_12_mws_esc_pdc"""
from .ops import box, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        e=x-box(x)
        skew=box(e.pow(3))/(box(e.square())+.01).pow(1.5)
        delta = skew.tanh()*e-.25*box(e)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
