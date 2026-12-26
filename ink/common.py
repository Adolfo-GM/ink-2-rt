"""Shared training and local file utilities."""
from __future__ import annotations
import ctypes, os, time, json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
WEIGHTS=ROOT/'weights'
DATA=ROOT/'data'
RUNS=ROOT/'runs'
REPORTS=ROOT/'reports'

def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
    for path in [WEIGHTS,RUNS,DATA,REPORTS,ROOT/'logs']:
        path.mkdir(parents=True,exist_ok=True)

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def journal(path, **fields):
    data=json.dumps(dict(utc=stamp(),**fields),allow_nan=False)
    print(data,flush=True)
    with Path(path).open('a',encoding='utf-8') as f:
        print(data,file=f)

@contextmanager
def awake():
    # Request system availability only during training. The display can still turn off.
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        yield
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

def atomic_save(obj,path):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.partial')
    torch.save(obj,temp)
    for i in range(5):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            if i==4: raise
            time.sleep(.25)

def export(model,path,**meta):
    state={k:(t.half() if t.is_floating_point() else t).detach().cpu().contiguous()
           for k,t in model.state_dict().items()}
    atomic_save(dict(weights=state,**meta),path)

def as_pil(x):
    return Image.fromarray((x.detach().clamp(0,1)*255+.5).byte().permute(1,2,0).cpu().numpy())

def load(path):
    return torch.load(path,weights_only=True,map_location="cpu")

def size(model):
    return sum(p.numel() for p in model.parameters())

def grid(pics,cols,sep=2):
    if isinstance(pics,torch.Tensor):
        pics=[as_pil(x) for x in pics]
    w,h=pics[0].size
    height=(len(pics)+cols-1)//cols
    out=Image.new('RGB',(cols*(w+sep)-sep,height*(h+sep)-sep),(33,32,41))
    for i,pic in enumerate(pics):
        out.paste(pic,(i%cols*(w+sep),i//cols*(h+sep)))
    return out
