"""Two-level low-resolution detail predictor with RGB skip connections."""
import torch
from torch import nn
import torch.nn.functional as F

def conv(a,b,k=3):
    return nn.Conv2d(a,b,k,padding=k//2)

class Detail(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.map=nn.Sequential(conv(c,c),nn.LeakyReLU(.12),conv(c,c))
    def forward(self,x):
        return x+self.map(x)*.25

class Ink(nn.Module):
    def __init__(self,c=64,depth=8):
        super().__init__()
        self.config=dict(c=c,depth=depth)
        self.input=conv(3,c)
        self.groups=nn.ModuleList(nn.Sequential(Detail(c),Detail(c)) for _ in range(depth//2))
        self.fuse=conv(c*(depth//2),c,1)
        self.bridge=nn.Sequential(conv(c,128),nn.PixelShuffle(2),nn.LeakyReLU(.12))
        self.fine=Detail(32)
        self.head2=conv(32,3)
        self.head4=nn.Sequential(conv(32,12),nn.PixelShuffle(2))
        with torch.no_grad():
            for m in (self.head2,self.head4[0]):
                m.weight.mul_(.03)
                m.bias.zero_()

    def forward(self,lr,scale=4,aux=False):
        h0=self.input(lr-.5)
        h=h0
        stages=[]
        for group in self.groups:
            h=group(h)
            stages.append(h)
        z=self.fine(self.bridge(self.fuse(torch.cat(stages,1))+h0))
        if aux or scale==2:
            x2=F.interpolate(lr,scale_factor=2,mode='bilinear',align_corners=False)+self.head2(z)
            if scale==2: return x2
        x4=F.interpolate(lr,scale_factor=4,mode='bilinear',align_corners=False)+self.head4(z)
        return (x4,x2) if aux else x4
