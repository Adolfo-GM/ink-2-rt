"""Enlarge a single image with Ink and save a lossless PNG."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from ink import Studio

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',choices=['clean','detail','restore','restore-only'],default='clean')
    parser.add_argument('--size',default='4x',help='2x, 4x, 4k, long edge in pixels, or WIDTHxHEIGHT')
    parser.add_argument('--tile',type=int,default=384)
    parser.add_argument('--device',choices=['cpu','cuda'])
    args=parser.parse_args()
    if args.output.suffix.lower()!='.png':parser.error('Use a .png output')
    if args.output.exists():parser.error('Output exists. Choose a new filename.')
    if args.tile<1:parser.error('Tile size must be positive')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA is unavailable')
    torch.set_num_threads(4)
    studio=Studio(args.device)
    with Image.open(args.input) as src:
        image,info,_=studio.enlarge(src,args.size,args.model,args.tile)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:
        image.save(f,format='PNG',compress_level=3)
    print(json.dumps(info,indent=2))

if __name__=='__main__':
    main()
