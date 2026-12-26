"""Standalone Ink path extracted from the Studio runtime."""
import time
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageOps
from .common import WEIGHTS, stamp, as_pil
from .scale import get_ink, upscale

def upscale_size(size,w,h):
    value=str(size).lower().strip()
    if value in ("2x","4x"):
        factor=int(value[0])
        return int(w*factor),int(h*factor)
    if value in ('4k','uhd'):value='3840'
    if value=='2k':value='2048'
    if value.isdecimal():
        ratio=int(value)/max(w,h)
        return max(1,round(w*ratio)),max(1,round(h*ratio))
    if 'x' in value or '×' in value:
        tw,th=map(int,value.replace('×','x').split('x'))
        if abs(tw/w-th/h)>.01*max(tw/w,th/h):
            raise ValueError("The output ratio must match the input. Choose 4K to preserve its shape.")
        return tw,th
    raise ValueError("Expected 2x, 4x, 4k or a long edge in pixels")

def validate_output(w,h):
    if min(w,h)<1 or max(w,h)>8192 or w*h>33554432:
        raise ValueError("Choose a smaller output, up to 8192 per side and 32 megapixels total")

def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

class Studio:
    def __init__(self,device=None,clean=None,detail=None,restore=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.paths={'clean':Path(clean or WEIGHTS/'ink-best.pt'),'detail':Path(detail or WEIGHTS/'ink-detail.pt'),
                    'restore':Path(restore or WEIGHTS/'ink-restore.pt')}
        self.paths['restore-only']=self.paths['restore']
        self.upscalers={}

    def load_upscaler(self,key):
        if key not in self.paths:raise ValueError("Unknown Ink variant")
        if key not in self.upscalers:self.upscalers[key]=get_ink(self.paths[key],self.device)
        return self.upscalers[key]

    def _enlarge(self,source,wh,variant,tile,report,initial):
        w,h=wh
        if source.shape[-2:]==(h,w):
            return source,None
        net=self.load_upscaler(variant)
        finish=self.load_upscaler('clean') if variant=='restore' else None
        plan=[]
        def update(i,j,n,total):
            if j==1:
                plan.append(n)
            if report:
                report(initial+(1-initial)*.95*(i+j/n)/total, f"Upscaling {i+1} of {total}")
        while True:
            try:
                final=upscale(net,source,(h,w),tile=tile,progress=update,finish=finish)
                break
            except torch.cuda.OutOfMemoryError:
                if tile<=96:raise
                plan.clear()
                tile=max(96,tile//2)
                torch.cuda.empty_cache()
        details=dict(variant=variant,updates=net.info['step'],passes=len(plan),tile=tile)
        if finish is not None and len(plan)>1:
            details.update(finish='clean',finish_updates=finish.info['step'])
        return final,details

    @torch.inference_mode()
    def enlarge(self,image,size='4k',variant='clean',tile=384,report=None):
        if report:report(.01,'Reading image')
        if not isinstance(image,Image.Image):raise ValueError("Expected a Pillow image")
        if max(image.size)>8192 or image.width*image.height>33554432:
            raise ValueError("Choose a source up to 8192 pixels per side and 32 megapixels")
        image=ImageOps.exif_transpose(image)
        w,h=upscale_size(size,image.width,image.height)
        validate_output(w,h)
        if w<=image.width and h<=image.height:
            raise ValueError("That size would not enlarge this image. Choose a larger size.")
        has_alpha=('A' in image.getbands()) or 'transparency' in image.info
        if has_alpha:
            rgba=image.convert('RGBA')
            alpha=rgba.getchannel('A')
        rgb=torch.from_numpy(np.asarray(image.convert("RGB")).copy()).to(self.device).permute(2,0,1).float()/255
        self.load_upscaler(variant)
        sync(self.device)
        now=time.perf_counter()
        final,details=self._enlarge(rgb,(w,h),variant,tile,report,.05)
        sync(self.device)
        secs=time.perf_counter()-now
        if not bool(torch.isfinite(final).all()):raise RuntimeError("Non-finite model output")
        result=as_pil(final)
        if has_alpha:result.putalpha(alpha.resize((w,h),Image.Resampling.LANCZOS))
        if report:report(.98,"Encoding PNG")
        return result,dict(kind='upscale',utc=stamp(),ink=details,source=list(image.size),output=[w,h],
                           scaling_s=round(secs,4),alpha=has_alpha),None
