#!/usr/bin/env python3
"""Convert an X-Restormer checkpoint (BasicSR .pth) to safetensors for stable-diffusion.cpp.

The checkpoints do not say which super-resolution factor they were trained for,
so pass --scale for the SR model (4 for the released sr_300k / net_g_latest SR
weights). The factor is stored as the length of a 1-D tensor named
"upscale_factor", which the loader reads back.

    python scripts/convert_xrestormer.py denoise_300k.pth xrestormer-denoise.safetensors
    python scripts/convert_xrestormer.py SR/net_g_latest.pth xrestormer-sr-x4.safetensors --scale 4
"""

import argparse

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="X-Restormer .pth checkpoint")
    ap.add_argument("output", help="output .safetensors path")
    ap.add_argument("--scale", type=int, default=1, help="super-resolution factor (1 for restoration models)")
    ap.add_argument("--fp16", action="store_true", help="store weights as float16 (half the size)")
    args = ap.parse_args()

    ckpt = torch.load(args.input, map_location="cpu", weights_only=True)
    state = ckpt.get("params_ema", ckpt.get("params", ckpt)) if isinstance(ckpt, dict) else ckpt
    if "patch_embed.proj.weight" not in state:
        raise SystemExit("not an X-Restormer checkpoint (patch_embed.proj.weight missing)")

    out = {}
    for name, t in state.items():
        t = t.detach().float().contiguous()
        # Only dense convolutions go to float16; depthwise kernels, norms, temperatures
        # and relative-position tables stay in float32.
        if args.fp16 and t.ndim == 4 and t.shape[1] != 1:
            t = t.half()
        out[name] = t
    if args.scale > 1:
        out["upscale_factor"] = torch.full((args.scale,), float(args.scale))
    save_file(out, args.output, metadata={"architecture": "X-Restormer", "scale": str(args.scale)})
    print(f"wrote {args.output}: {len(out)} tensors, scale {args.scale}")


if __name__ == "__main__":
    main()
