#!/usr/bin/env python3
"""Convert a NAFNet checkpoint (BasicSR .pth) to safetensors for stable-diffusion.cpp.

The deblurring models (GoPro, REDS) are evaluated by the authors with TLC, which
replaces the global average pool of the channel attention with a sliding mean of
1.5x the training crop (384 px). The checkpoints do not record it, so the script
turns it on for those models (detected by their [1, 1, 1, 28] encoder) and stores
the window as the length of a 1-D tensor named "tlc_kernel". Override with
--tlc 0 (global pool) or --tlc N.

    python scripts/convert_nafnet.py NAFNet-SIDD-width64.pth nafnet-sidd-width64.safetensors
    python scripts/convert_nafnet.py NAFNet-GoPro-width64.pth nafnet-gopro-width64.safetensors
"""

import argparse

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="NAFNet .pth checkpoint")
    ap.add_argument("output", help="output .safetensors path")
    ap.add_argument("--tlc", type=int, default=-1,
                    help="TLC window in full-resolution pixels; 0 = global pool, default: 384 for GoPro/REDS-style models")
    args = ap.parse_args()

    ckpt = torch.load(args.input, map_location="cpu", weights_only=True)
    state = ckpt.get("params_ema", ckpt.get("params", ckpt)) if isinstance(ckpt, dict) else ckpt
    if "intro.weight" not in state or "downs.0.weight" not in state:
        raise SystemExit("not a NAFNet checkpoint (intro.weight / downs.0.weight missing)")

    enc = []
    while f"downs.{len(enc)}.weight" in state:
        i, n = len(enc), 0
        while f"encoders.{i}.{n}.conv1.weight" in state:
            n += 1
        enc.append(n)
    tlc = args.tlc if args.tlc >= 0 else (384 if enc == [1, 1, 1, 28] else 0)

    out = {}
    for name, t in state.items():
        t = t.detach().float().contiguous()
        out[name] = t
    if tlc > 0:
        out["tlc_kernel"] = torch.zeros(tlc)
    save_file(out, args.output, metadata={"architecture": "NAFNet", "tlc_kernel": str(tlc)})
    print(f"wrote {args.output}: encoders {enc}, TLC window {tlc or 'off (global pool)'}")


if __name__ == "__main__":
    main()
