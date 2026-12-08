# X-Restormer

[X-Restormer](https://github.com/Andrew0613/X-Restormer) ([paper](https://arxiv.org/abs/2310.11881))
is a general image-restoration network. It is a Restormer-style U-Net that pairs
transposed channel attention with overlapping window attention. The authors
release one checkpoint per task. All of them run through the standard upscaler
path (`-M upscale`, or `load_upscaler` in DGL), and the architecture is detected
from the weights.

| Task | Checkpoint (authors' folder) | Converted file | Output size |
| --- | --- | --- | --- |
| Denoising | `Denoising/denoise_300k.pth` | `xrestormer-denoise.safetensors` | same as input |
| Deblurring | `Deblurring/net_g_latest.pth` | `xrestormer-deblur.safetensors` | same as input |
| Deraining | `Deraining/net_g_155000.pth` | `xrestormer-derain.safetensors` | same as input |
| Dehazing | `Dehazing/dehaze_300k.pth` | `xrestormer-dehaze.safetensors` | same as input |
| Super-resolution | `SR/net_g_latest.pth` | `xrestormer-sr-x4.safetensors` | 4x |

## Getting the weights

The checkpoints are in the authors'
[Google Drive folder](https://drive.google.com/drive/folders/16WxegSAN_sescgrfW4ZMO4b6TcR_7T24)
(also on [Baidu Netdisk](https://pan.baidu.com/s/1OvyRe6u08HXFQI8NACOhdg?pwd=im3q)). Each is 104 MB.
Convert them to safetensors. The SR checkpoint does not record its scale, so pass `--scale 4`:

```powershell
pip install gdown torch safetensors
python -m gdown --folder https://drive.google.com/drive/folders/16WxegSAN_sescgrfW4ZMO4b6TcR_7T24
python scripts\convert_xrestormer.py X-Restormer\Denoising\denoise_300k.pth xrestormer-denoise.safetensors
python scripts\convert_xrestormer.py X-Restormer\SR\net_g_latest.pth xrestormer-sr-x4.safetensors --scale 4
```

Add `--fp16` to halve the file size.

## Usage

```powershell
.\bin\Release\sd-cli.exe -M upscale --upscale-model xrestormer-denoise.safetensors -i noisy.png -o clean.png
.\bin\Release\sd-cli.exe -M upscale --upscale-model xrestormer-sr-x4.safetensors -i small.png -o large.png
```

## Notes and limitations

- Inputs are reflect padded on the right and bottom to a multiple of 64 (16 for
  the 4x model), then cropped back. This matches the reference test code.
- The channel attention spans the whole tile, so small tiles change the result.
  X-Restormer therefore raises `--upscale-tile-size` so the network sees at least
  512x512 pixels: 512 input pixels for the restoration models, 128 for the 4x model
  (which runs at the output size). A 512x512 network tile needs about 1.4 GB of
  compute memory; for the 4x model, `--upscale-tile-size N` means a network tile of
  4N, so memory grows 16x faster with N.
- The SR model upsamples bilinearly first and runs at the output resolution, so
  it costs as much as restoring the 4x image.
- Tiling is exact only when the image fits in one tile. Denoising and deblurring
  tolerate 512 tiles well. Dehazing depends on global context, so tiles drift
  visibly; use a tile size that covers the image when VRAM allows (a 768x1024
  image takes about 4.3 GB as one tile).

## Accuracy

Mean absolute difference against the PyTorch reference (0-255 scale), Vulkan on
an RTX 5070 Ti unless noted:

| Model | Image | Tiling | Mean | Max |
| --- | --- | --- | --- | --- |
| Denoise | 300x220 | one tile | 0.02 | 1 |
| Denoise (CPU) | 300x220 | one tile | 0.02 | 1 |
| Deblur | 300x220 | one tile | 0.03 | 1 |
| Deblur (CPU) | 300x220 | one tile | 0.03 | 1 |
| Derain | 300x220 | one tile | 0.01 | 1 |
| Dehaze | 300x220 | one tile | 0.15 | 3 |
| SR x4 | 75x55 to 300x220 | one tile | 0.02 | 1 |
| Denoise | 768x1024 | 512 tiles | 0.35 | 26 (0.01% of pixels > 8) |
| Dehaze | 768x1024 | 512 tiles | 3.27 | 41 (14% of pixels > 8) |
| Dehaze | 768x1024 | one tile | 0.14 | 11 |

A 300x220 image takes about 1.2 s and a 768x1024 image 12-17 s, model load included.
