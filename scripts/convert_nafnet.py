#!/usr/bin/env python3
"""Convert a NAFNet checkpoint to safetensors for stable-diffusion.cpp.

Accepts the authors' BasicSR .pth files and the ClearView deraining models
(dronefreak/clearview-derain-nafnet{,-small,-large}, .pth or model.safetensors),
whose blocks use different names for the same layers; they are renamed here.

The deblurring models (GoPro, REDS) are evaluated by the authors with TLC, which
replaces the global average pool of the channel attention with a sliding mean of
1.5x the training crop (384 px). The checkpoints do not record it, so the script
turns it on for those models (detected by their [1, 1, 1, 28] encoder) and stores
the window as the length of a 1-D tensor named "tlc_kernel". Override with
--tlc 0 (global pool) or --tlc N.

    python scripts/convert_nafnet.py NAFNet-SIDD-width64.pth nafnet-sidd-width64.safetensors
    python scripts/convert_nafnet.py NAFNet-GoPro-width64.pth nafnet-gopro-width64.safetensors
    python scripts/convert_nafnet.py clearview-derain-nafnet.pth nafnet-derain.safetensors
"""

import argparse

import re

import torch
from safetensors.torch import save_file


# ClearView block names -> megvii/BasicSR names
CLEARVIEW_RENAMES = {
    "dwconv": "conv2",
    "sca.conv": "sca.1",
    "conv2": "conv3",
    "conv3": "conv4",
    "conv4": "conv5",
}


def load_state(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("params_ema", "params", "model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    state = {k.removeprefix("module."): v for k, v in ckpt.items() if torch.is_tensor(v)}
    return state


def from_clearview(state):
    pattern = re.compile(r"^((?:encoders|decoders)\.\d+|middle_blks)\.(\d+)\.(.+)\.(weight|bias)$")
    out = {}
    for name, t in state.items():
        m = pattern.match(name)
        if m and m.group(3) in CLEARVIEW_RENAMES:
            name = f"{m.group(1)}.{m.group(2)}.{CLEARVIEW_RENAMES[m.group(3)]}.{m.group(4)}"
        out[name] = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="NAFNet .pth or .safetensors checkpoint")
    ap.add_argument("output", help="output .safetensors path")
    ap.add_argument("--tlc", type=int, default=-1,
                    help="TLC window in full-resolution pixels; 0 = global pool, default: 384 for GoPro/REDS-style models")
    args = ap.parse_args()

    state = load_state(args.input)
    clearview = any(k.endswith(".dwconv.weight") for k in state)
    if clearview:
        state = from_clearview(state)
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
    print(f"wrote {args.output}: {'ClearView, ' if clearview else ''}encoders {enc}, TLC window {tlc or 'off (global pool)'}")


if __name__ == "__main__":
    main()
