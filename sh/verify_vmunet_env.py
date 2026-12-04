"""Environment acceptance check; no dataset or pretrained weights required."""
import argparse
import sys
from pathlib import Path
from importlib.metadata import version
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torchvision
import torchaudio
import numpy as np
import scipy
import causal_conv1d
import mamba_ssm
import selective_scan_cuda
import SimpleITK
from medpy import metric
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from models.vmunet.vmunet import VMUNet
import research_run

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,choices=(0,1),default=1)
    args=parser.parse_args()
    assert sys.version_info[:2]==(3,8)
    assert torch.__version__=="1.13.0+cu117" and torch.version.cuda=="11.7"
    assert not torch._C._GLIBCXX_USE_CXX11_ABI
    for package in ("torch","torchvision","torchaudio","numpy","scipy","timm","triton","transformers","causal-conv1d","mamba-ssm","MedPy","SimpleITK"):
        print(package,version(package))
    mask=np.zeros((8,8),dtype=np.uint8); mask[2:5,2:5]=1
    assert metric.binary.dc(mask,mask)==1 and metric.binary.hd95(mask,mask)==0
    print("IMPORTS_AND_METRICS PASS")
    if not args.gpu:
        print("GPU_CHECK SKIPPED by VERIFY_GPU=0; GPU readiness NOT verified")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use VERIFY_GPU=0 only on CPU install nodes")
    print("GPU",torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))
    # Direct causal convolution and scan kernels, then actual VM-UNet forward/backward.
    x=torch.randn(1,8,16,device="cuda",requires_grad=True)
    w=torch.randn(8,3,device="cuda",requires_grad=True)
    z=causal_conv1d.causal_conv1d_fn(x,w)
    z.sum().backward()
    assert torch.isfinite(z).all() and torch.isfinite(x.grad).all()
    u=torch.randn(1,8,16,device="cuda",requires_grad=True)
    delta=torch.rand_like(u)
    A=-torch.rand(8,4,device="cuda")
    B=torch.rand(8,4,device="cuda")
    C=torch.rand(8,4,device="cuda")
    out=selective_scan_fn(u,delta,A,B,C)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(u.grad).all()
    for channels,classes in ((1,9),(3,1)):
        model=VMUNet(input_channels=3,num_classes=classes,depths=[2,2,2,2],depths_decoder=[2,2,2,1],drop_path_rate=.2).cuda().train()
        sample=torch.randn(1,channels,64,64,device="cuda")
        output=model(sample)
        assert tuple(output.shape)==(1,classes,64,64) and torch.isfinite(output).all()
        output.mean().backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(torch.count_nonzero(g).item()>0 for g in grads)
        torch.cuda.synchronize()
        print("VMUNET_FORWARD_BACKWARD PASS",channels,classes)
        del model,sample,output,grads
        torch.cuda.empty_cache()
    print("GPU_CHECK PASS (synthetic tensors; no dataset/pretrained validation)")

if __name__=="__main__":
    main()
