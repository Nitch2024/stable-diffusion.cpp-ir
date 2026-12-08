#!/usr/bin/env python3
"""Convert DA-CLIP + universal IR-SDE checkpoints (https://github.com/Algolzw/daclip-uir)
into one safetensors file for sd-cli's upscaler path.

    python convert_daclip.py daclip_ViT-B-32.pt universal-ir.pth daclip-uir.safetensors [--fp16]

Tensor layout of the output:
    clip.*        DA-CLIP image tower (open_clip ViT-B/32)
    control.*     DA-CLIP controller tower (copy of the tower plus zero_modules)
    unet.*        ConditionalUNet noise predictor
The open_clip "proj" matrices are stored transposed as "proj.weight" and the fused
attention "in_proj_weight/bias" as "in_proj.weight/bias".
Note: torch.load of the DA-CLIP checkpoint needs weights_only=False (it stores numpy
scalars); only run this on files from a source you trust.
"""
import argparse
import torch
from safetensors.torch import save_file


def tower(sd, src, dst, out, fp16):
    for k, v in sd.items():
        if not k.startswith(src):
            continue
        n = k[len(src):]
        n = n.replace("transformer.transformer.", "transformer.")
        n = n.replace("attn.in_proj_weight", "attn.in_proj.weight").replace("attn.in_proj_bias", "attn.in_proj.bias")
        if n == "proj":
            n, v = "proj.weight", v.t()
        v = v.float().contiguous()
        if fp16 and v.dim() >= 2 and n not in ("positional_embedding",):
            v = v.half()
        out[dst + n] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("daclip")
    ap.add_argument("unet")
    ap.add_argument("output")
    ap.add_argument("--fp16", action="store_true", help="store matrices as float16 (half the size)")
    a = ap.parse_args()

    ck = torch.load(a.daclip, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    out = {}
    tower(sd, "clip.visual.", "clip.", out, a.fp16)
    tower(sd, "visual_control.", "control.", out, a.fp16)
    if "control.transformer.zero_modules.0.weight" not in out:
        raise SystemExit("not a DA-CLIP checkpoint (no visual_control.transformer.zero_modules)")

    u = torch.load(a.unet, map_location="cpu")
    u = u.get("state_dict", u) if isinstance(u, dict) else u
    for k, v in u.items():
        k = k[7:] if k.startswith("module.") else k
        k = k.replace(".fn.fn.", ".attn.").replace(".fn.norm.", ".norm.")
        v = v.float().contiguous()
        if k.endswith(".g") or k == "prompt":
            v = v.reshape(-1)
        out["unet." + k] = v.half() if a.fp16 and v.dim() >= 2 else v
    save_file(out, a.output)
    print(f"wrote {len(out)} tensors to {a.output}")


if __name__ == "__main__":
    main()
