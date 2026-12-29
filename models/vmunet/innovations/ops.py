"""BCHW operations. Spatial statistics are evaluated in float32."""
import torch
from torch import nn
import torch.nn.functional as F


def box(x, k=3):
    return F.avg_pool2d(x, k, 1, k//2, count_include_pad=False)


def high(x):
    return x - box(x)


def mag(x):
    return x.abs().mean(1, keepdim=True)


def dot(x, y):
    return (x*y).mean(1, keepdim=True)


def cos(x, y):
    return F.cosine_similarity(x, y, dim=1, eps=1e-5).unsqueeze(1)


def spatial(x):
    return x.mean((-2,-1), keepdim=True)


def axis(x):
    p = F.pad(x, (1,1,1,1), mode='replicate')
    return (p[:,:,1:-1,:-2]+p[:,:,1:-1,2:])/2, (p[:,:,:-2,1:-1]+p[:,:,2:,1:-1])/2


def pool(x):
    return F.avg_pool2d(x, 2, 2)


def lift(x):
    return F.interpolate(x, scale_factor=2, mode='nearest')


def phase(x):
    return x - lift(pool(x))


def layout(x):
    return x.permute(0,3,1,2).float()


def restore(x, ref):
    return x.permute(0,2,3,1).to(ref.dtype).contiguous()


class Correction(nn.Module):
    def __init__(self, channels, gain):
        super().__init__()
        self.gain = gain
        self.strength = nn.Parameter(torch.ones(1,channels,1,1))

    def scale(self):
        return self.gain * self.strength.tanh()

def adjacent(x):
    p=F.pad(x,(1,1,1,1),mode='replicate')
    return (p[:,:,1:-1,:-2],p[:,:,1:-1,2:],p[:,:,:-2,1:-1],p[:,:,2:,1:-1])

def forwarddiff(x):
    p=F.pad(x,(0,1,0,1),mode='replicate')
    return p[:,:,:-1,1:]-x,p[:,:,1:,:-1]-x

def subcells(x):
    return x[:,:,::2,::2],x[:,:,::2,1::2],x[:,:,1::2,::2],x[:,:,1::2,1::2]

def routes(x):
    u=x.flatten(2)
    v=x.transpose(-1,-2).flatten(2)
    return torch.stack((u,v,u.flip(-1),v.flip(-1)),1)

def graph(x, guide, mode):
    ns=adjacent(x)
    gs=adjacent(guide)
    if mode=='signed':
        w=[cos(guide,t) for t in gs]
    elif mode=='flux':
        w=[1/(1+mag(t-guide)) for t in gs]
    else:
        w=[torch.exp(-mag(t-guide)) for t in gs]
    return sum((t-x)*q for t,q in zip(ns,w))/(1+sum(q.abs() for q in w))
