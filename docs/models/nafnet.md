# NAFNet

[NAFNet](https://github.com/megvii-research/NAFNet) ([paper](https://arxiv.org/abs/2204.04676)) is a
simple, fast U-Net for image restoration built from convolutions, gating and channel attention, with no
self-attention. The authors release models for real camera noise and motion blur. They run through the
standard upscaler path (`-M upscale`, or `load_upscaler` in DGL), and the architecture is detected from
the weights. The output is the same size as the input.

| Model | Trained on | Task | Size | Download |
| --- | --- | --- | --- | --- |
| NAFNet-SIDD-width32 | SIDD | Real camera noise | 117 MB | [Google Drive](https://drive.google.com/file/d/1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ/view) |
| NAFNet-SIDD-width64 | SIDD | Real camera noise | 464 MB | [Google Drive](https://drive.google.com/file/d/14Fht1QQJ2gMlk4N1ERCRuElg8JfjrWWR/view) |
| NAFNet-GoPro-width32 | GoPro | Motion blur | 69 MB | [Google Drive](https://drive.google.com/file/d/1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj/view) |
| NAFNet-GoPro-width64 | GoPro | Motion blur | 272 MB | [Google Drive](https://drive.google.com/file/d/1S0PVRbyTakYY9a82kujgZLbMihfNBLfC/view) |
| NAFNet-REDS-width64 | REDS | Motion blur with JPEG artifacts | 272 MB | [Google Drive](https://drive.google.com/file/d/14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X/view) |

### Deraining models (ClearView)

[ClearView](https://github.com/dronefreak/clearview) (Apache-2.0) trains the same NAFNet network to remove
rain, on a mix of synthetic and real rain (Rain13K, DDN-Data, SPA-Data, RealRain-1k), so it holds up on real
photos. Its block names differ from the authors' release; the converter detects and renames them.

| Model | Width / blocks | Size (safetensors) | Download |
| --- | --- | --- | --- |
| NAFNet Small | 16, [1,1,1,1], middle 1 | 4.6 MB | [clearview-derain-nafnet-small](https://huggingface.co/dronefreak/clearview-derain-nafnet-small) |
| NAFNet Mid | 32, [2,2,4,8], middle 4 | 57 MB | [clearview-derain-nafnet](https://huggingface.co/dronefreak/clearview-derain-nafnet) |
| NAFNet Large | 64, [2,2,4,8], middle 12 | 465 MB | [clearview-derain-nafnet-large](https://huggingface.co/dronefreak/clearview-derain-nafnet-large) |

The authors' "Baseline" models use a different network, and NAFSSR is stereo (left and right images), so
neither is supported.

## Getting the weights

Download a checkpoint and convert it to safetensors:

```powershell
pip install gdown torch safetensors
python -m gdown 14Fht1QQJ2gMlk4N1ERCRuElg8JfjrWWR -O NAFNet-SIDD-width64.pth
python scripts\convert_nafnet.py NAFNet-SIDD-width64.pth nafnet-sidd-width64.safetensors
```

The ID after `gdown` is the file ID from the download link.

The ClearView models are on Hugging Face as `model.safetensors` (or `.pth`); either converts:

```powershell
curl.exe -L -o clearview-nafnet.safetensors https://huggingface.co/dronefreak/clearview-derain-nafnet/resolve/main/model.safetensors
python scripts\convert_nafnet.py clearview-nafnet.safetensors nafnet-derain.safetensors
```

The GoPro and REDS models are evaluated by the authors with TLC (test-time local converter): the global
average pooling in each block becomes a 384-pixel sliding window. The checkpoints do not record this, so the
converter turns it on for these models and stores it in the file. Pass `--tlc 0` to use global pooling,
or `--tlc N` for another window.

## Usage

```powershell
.\bin\Release\sd-cli.exe -M upscale --upscale-model nafnet-sidd-width64.safetensors -i photo.png -o clean.png
.\bin\Release\sd-cli.exe -M upscale --upscale-model nafnet-gopro-width64.safetensors -i shaky.png -o sharp.png
```

## Notes and limitations

- The SIDD models are trained on real smartphone sensor noise. On strong synthetic Gaussian noise
  (for example sigma 25) the official PyTorch model breaks down into noise as well; use X-Restormer's
  denoise model for that.
- Tiles are at least 512 pixels, as for X-Restormer. Each block pools over the whole tile (or the TLC
  window), so tiling shifts the result slightly; a tile size larger than the image disables tiling.
- Activations reach about 1e5, beyond float16's range, so NAFNet runs its convolutions in float32 and
  keeps its weights in float32.
- Inputs are zero padded on the right and bottom to a multiple of 16 and cropped back, as in the reference.

## Accuracy

Mean absolute difference against the official PyTorch models (0-255 scale, float32, TLC for GoPro/REDS),
Vulkan on an RTX 5070 Ti unless noted. Test images: a portrait with Gaussian blur (sigma 2) for deblurring and
Gaussian noise (sigma 8) for denoising.

| Model | Image | Tiling | Mean | Max |
| --- | --- | --- | --- | --- |
| GoPro-width32 | 300x220 | one tile | 0.007 | 1 |
| GoPro-width64 | 300x220 | one tile | 0.011 | 1 |
| GoPro-width64 (CPU) | 300x220 | one tile | 0.011 | 1 |
| REDS-width64 | 300x220 | one tile | 0.020 | 1 |
| SIDD-width32 | 300x220 | one tile | 0.015 | 1 |
| SIDD-width64 | 300x220 | one tile | 0.020 | 1 |
| SIDD-width64 (CPU) | 300x220 | one tile | 0.018 | 1 |
| GoPro-width64 | 768x1024 | one tile | 0.015 | 1 |
| REDS-width64 | 768x1024 | one tile | 0.022 | 2 |
| SIDD-width32 | 768x1024 | one tile | 0.014 | 1 |
| SIDD-width64 | 768x1024 | one tile | 0.018 | 1 |
| GoPro-width64 | 768x1024 | 512 tiles | 0.38 | 27 (0.23% of pixels > 8) |
| REDS-width64 | 768x1024 | 512 tiles | 0.22 | 17 (0.05% of pixels > 8) |
| SIDD-width32 | 768x1024 | 512 tiles | 0.44 | 12 (0.01% of pixels > 8) |
| SIDD-width64 | 768x1024 | 512 tiles | 0.70 | 16 (0.04% of pixels > 8) |

ClearView deraining models against ClearView's own PyTorch code, on DA-CLIP's rainy sample (481x321, one
tile): PSNR 63.7 dB (Small), 63.2 dB (Mid), 64.3 dB (Large); maximum difference 1/255.

A 300x220 image takes 0.4-0.8 s and a 768x1024 image about 2.5 s, model load included.
