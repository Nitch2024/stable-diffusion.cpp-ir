# DA-CLIP universal image restoration

[DA-CLIP](https://github.com/Algolzw/daclip-uir) ([paper](https://arxiv.org/abs/2310.01018)) restores images
with a single model for ten degradation types: noise, motion blur, JPEG artifacts, haze, rain, raindrops,
low light, shadows, snow and missing regions (inpainting). There is nothing to choose: the model recognizes the
degradation itself. It runs through the standard upscaler path (`-M upscale`, or `load_upscaler` in DGL), and
the architecture is detected from the weights. The output is the same size as the input.

How it works:

1. DA-CLIP, a CLIP ViT-B/32 with an extra "controller" image tower, looks at a 224x224 view of the whole image
   and produces two 512-d embeddings: what the image shows and how it is degraded.
2. A conditional U-Net predicts noise. The degradation embedding becomes a learned prompt added to the time
   embedding, and the content embedding conditions the cross-attention of the innermost levels.
3. IR-SDE, a mean-reverting stochastic differential equation, starts from the degraded image plus Gaussian
   noise and runs 100 denoising steps toward the clean image.

## Getting the weights

The authors publish both checkpoints on Hugging Face at
[weblzw/daclip-uir-ViT-B-32-irsde](https://huggingface.co/weblzw/daclip-uir-ViT-B-32-irsde) (MIT license):
`daclip_ViT-B-32.pt` (1.7 GB, of which only the image towers are kept) and `universal-ir.pth` (196 MB).
Convert both into one file:

```powershell
pip install torch safetensors
python scripts\convert_daclip.py daclip_ViT-B-32.pt universal-ir.pth daclip-uir.safetensors
```

The result is 927 MB, or 464 MB with `--fp16` (same output to within 66 dB PSNR). The DA-CLIP checkpoint stores numpy values, so the
converter loads it with `weights_only=False`; only convert files from a source you trust.

## Usage

```powershell
.\bin\Release\sd-cli.exe -M upscale --upscale-model daclip-uir.safetensors -i rainy.png -o clean.png
```

The sampler is random. Runs are reproducible with the default seed (42); set the environment variable
`SD_DACLIP_SEED` to another number for a different sample.

## Notes and limitations

- It is slow: the U-Net runs 100 times. On an RTX 5070 Ti Laptop GPU (Vulkan) a 256x256 image takes about
  18 s, 481x321 about 64 s and 840x640 (four 512 tiles) about 400 s. Direct convolution and flash attention are always on for this model, because
  they halve the time.
- The degradation is detected once from the whole image, then the image is restored in tiles of at least
  512 pixels. Each tile gets its own noise, so overlaps are blended.
- The authors trained at 256x256. Large images work, but the result is best when the degradation is visible at
  that scale.
- The CLIP towers run with float32 matrix products. In float16 the controller's contribution to the last
  layers drifts enough to change the content embedding noticeably.
- Only the universal IR-SDE model is supported, not the earlier single-task IR-SDE checkpoints.

## Accuracy

Compared against the official PyTorch code (float32, no TF32), Vulkan on an RTX 5070 Ti, using the authors'
sample images:

| Part | Result |
| --- | --- |
| Degradation embedding | cosine similarity 0.99999 |
| Content embedding | cosine similarity 0.9999 |
| U-Net noise prediction, t = 100 | mean abs difference 0.0006 (mean magnitude 0.78) |
| U-Net noise prediction, t = 37 | mean abs difference 0.0016 (mean magnitude 1.03) |
| U-Net noise prediction, t = 1 | mean abs difference 0.010 (mean magnitude 2.36) |

Whole restorations cannot match exactly because the noise is random. Two PyTorch runs with different seeds on
`00006.jpg` differ by 29.4 dB PSNR. Our output differs from PyTorch's by the same amount: 29.4 dB on
`00006.jpg`, 32.5 dB on `079.png` and 34.8 dB on `3_rain.png`.
