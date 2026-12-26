"""Tiled 2x and 4x inference and combinations for larger target sizes."""
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from .upscaler import Ink
from .common import WEIGHTS,load

def tile_span(length,limit):
    """Distribute work evenly, avoiding an almost entirely redundant last tile."""
    if length<=limit:return length
    count=math.ceil(length/limit)
    return min(limit,16*math.ceil(length/(16*count)))

def get_ink(path=None,device=None,half=True):
    device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    check=load(path or WEIGHTS/"ink-best.pt")
    if check.get("arch")!="Ink":raise ValueError("This is not an Ink checkpoint")
    net=Ink(**check["config"])
    net.load_state_dict(check["weights"],strict=True)
    net=net.to(device=device,memory_format=torch.channels_last)
    if half and device.type=="cuda":net=net.half()
    net.requires_grad_(False).eval()
    net.info={k:v for k,v in check.items() if k!='weights'}
    return net

@torch.inference_mode()
def tiled(net,x,factor=4,tile=384,halo=24,strength=1.0,progress=None):
    """x is one RGB image in CHW format with 0..1 values. Keep only each tile's valid core."""
    if factor not in (2,4):raise ValueError("Use a 2x or 4x pass")
    if not 0.<=strength<=2.:raise ValueError("Expected detail strength from zero to two")
    if tile<1 or halo<0:raise ValueError("Invalid tiling")
    if x.ndim!=3 or x.shape[0]!=3:raise ValueError("Expected one RGB image")
    param=next(net.parameters())
    device=param.device
    h,w=x.shape[1:]
    out=torch.empty(3,h*factor,w*factor,device=device,dtype=torch.float32)
    z=x[None].to(device=device,dtype=torch.float32,memory_format=torch.channels_last)
    pad=F.pad(z,(halo,)*4,mode='reflect' if min(h,w)>halo else 'replicate')
    # Keep a constant input shape for all tiles, including the last row/column.
    th=tile_span(h,tile);tw=tile_span(w,tile)
    total=math.ceil(h/th)*math.ceil(w/tw);i=0
    for yy in range(0,h,th):
        sy=min(yy,h-th)
        for xx in range(0,w,tw):
            sx=min(xx,w-tw)
            patch=pad[:,:,sy:sy+th+2*halo,sx:sx+tw+2*halo].contiguous(memory_format=torch.channels_last)
            up=net(patch.to(dtype=param.dtype),scale=factor).float()
            if strength!=1.:
                baseline=F.interpolate(patch,scale_factor=factor,mode='bicubic',align_corners=False)
                up=baseline.lerp(up,strength)
            cy=(yy-sy+halo)*factor;cx=(xx-sx+halo)*factor
            nh=min(th,h-yy)*factor;nw=min(tw,w-xx)*factor
            out[:,yy*factor:yy*factor+nh,xx*factor:xx*factor+nw]=up[0,:,cy:cy+nh,cx:cx+nw]
            i+=1
            if progress:progress(i,total)
    return out.clamp_(0,1)

def fit(x,h,w,method='bicubic'):
    if x.shape[1:]==(h,w):return x
    if min(h,w)<1:raise ValueError("Target must be positive")
    return F.interpolate(x[None].float(),size=(h,w),mode=method,antialias=True,align_corners=False)[0].clamp_(0,1)

def plan(ratio):
    """Run an odd 2x stage first so the largest pass uses the efficient 4x head."""
    if ratio<=1.:return []
    n=max(1,math.ceil(math.log2(ratio/1.16)))
    return [2]*(n%2)+[4]*(n//2)

@torch.inference_mode()
def upscale(net,x,target,*,tile=384,halo=24,strength=1.,passes=None,progress=None,finish=None):
    """Target is a (height,width) pair. Resize once to the exact pixel grid if needed."""
    h,w=target
    if min(h,w)<1 or max(h,w)>8192 or h*w>33554432:
        raise ValueError("Expected an image up to 32 megapixels and 8192 pixels per side")
    ratio=max(h/x.shape[1],w/x.shape[2])
    if passes is None:passes=plan(ratio)
    current=x
    for i,factor in enumerate(passes):
        excess=max(current.shape[1]*factor/h,current.shape[2]*factor/w)
        area=current.shape[1]*current.shape[2]*factor**2
        if i==len(passes)-1 and (area>28000000 or (i>0 and excess>1.15)):
            # Cap the last intermediate, favoring full input detail on single passes.
            current=fit(current,math.ceil(h/factor),math.ceil(w/factor))
        def cb(j,n):
            if progress:progress(i,j,n,len(passes))
        # A compressed file only needs artifact removal once. Subsequent
        # passes see a fresh tensor and use the clean enlargement weights.
        model=finish if i>0 and finish is not None else net
        current=tiled(model,current,factor,tile,halo,strength,cb)
    return fit(current,h,w)
