"""无第三方依赖；边界用复制延拓，避免循环卷绕和零填充虚假边缘。"""
import torch
import torch.nn.functional as F

def mean(x, k):
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p,p,p,p), mode="replicate"), k, stride=1)

def neighbors(x, r=1):
    h,w = x.shape[-2:]
    p = F.pad(x,(r,r,r,r),mode="replicate")
    return (p[:,:,r:r+h,:w],p[:,:,r:r+h,2*r:2*r+w],
            p[:,:,:h,r:r+w],p[:,:,2*r:2*r+h,r:r+w])

def validate(x, c):
    if x.ndim != 4 or x.shape[1] != c or min(x.shape[-2:]) < 1:
        raise ValueError("Expected BCHW with configured channels")

def rms(x, dim=1):
    return (x.square().mean(dim=dim, keepdim=True)+1e-6).sqrt()
