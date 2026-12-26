# ink-2-rt

INT8 quantization-aware fine-tuned (QAT) 2x and 4x anime super-resolution in PyTorch. `ink-2-rt` compresses `ink-2` to **717 KB** using per-channel INT8 weights and INT8 activation fake-quantization, preserving FP16 visual fidelity for realtime edge and mobile NPU deployment.

![A 32 × 24 eye crop beside the 2× and 4× Ink-2 RT outputs](examples/rt_eye_comparison.png)

Iris-2 generated the source at its native 448 × 672 resolution with upscaling disabled. We downsampled it to 112 × 168 and cropped a single [32 × 24 eye](examples/eye.png). Ink-2 RT processed that crop independently at [2×](examples/eye-2x.png) and [4×](examples/eye-4x.png). The panels use the same display size so you can compare the pixels.

The CLI runs the dequantized QAT weights in `weights/ink-best.pt`. The packed INT8 export is `weights/ink-2-rt-int8.pt`.

## Summary

| Model | Parameters | Precision | Weight Size | 4x PSNR | 2x PSNR |
|---|---:|---|---:|---:|---:|
| ink-2 | 705,775 | FP16 | 1.43 MB | 31.959 dB | 36.889 dB |
| **ink-2-rt** | **705,775** | **INT8 QAT** | **717 KB** | **31.883 dB** | **36.802 dB** |

### Latency (4x upscale)

| Input -> Output | Compute / Frame | RTX 5070 (Measured FP16) | Snapdragon XR2 Hexagon NPU (Est. INT8) |
|---|---:|---:|---:|
| 128x128 -> 512x512 | ~23 GFLOPs | 4.10 ms (244 FPS) | ~4-6 ms (160-250 FPS) |
| 192x192 -> 768x768 | ~52 GFLOPs | 5.49 ms (182 FPS) | ~8-12 ms (85-125 FPS) |
| 270x270 -> 1080x1080 | ~102 GFLOPs | 7.12 ms (141 FPS) | ~15-22 ms (45-65 FPS) |

## Quickstart

```sh
python -m pip install -r requirements.txt
python upscale.py examples/eye.png output-2x.png --size 2x --device cpu
python upscale.py examples/eye.png output-4x.png --size 4x --device cpu
```

## Quantization-Aware Training

The training example uses the FP16 checkpoint from a sibling [Ink-2](https://github.com/Adolfo-GM/ink-2) checkout.

```sh
python train_qat.py --base ../ink-2/weights/ink-best.pt --data /path/to/images --epochs 8 --batch 16
```

## License

Apache License 2.0. Copyright 2026 Adolfo GM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
