"""Write a LilBuddy pack: the readout, baseline and rotation LilBuddy uses, in one file (about 130 MB for
Qwen3-1.7B), so it can run where the sibling repos' caches are not (a Hugging Face Space).

    python export_pack.py                       # -> pack/Qwen3-1.7B.pack.pt
    python export_pack.py --smoke               # plumbing check on a tiny random model

Needs what LilBuddy itself needs locally: SelfSteeringAI and OffsetResolvedJspaceLens next to this folder.
"""
import argparse
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--ssai", default=os.path.join(HERE, "..", "SelfSteeringAI"))
    ap.add_argument("--orl", default=os.path.join(HERE, "..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.device, a.dtype = "cpu", "float32"
    from buddy.brain import load, ss_path
    ss_path(a.ssai)
    from buddy.pack import export
    brain = load(a)
    tag = "smoke" if a.smoke else a.model.split("/")[-1]
    out = a.out or os.path.join(HERE, "pack", f"{tag}.pack.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    export(brain, "smoke" if a.smoke else a.model, out)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB). Put it next to the Space's Dockerfile (see space/).")


if __name__ == "__main__":
    main()
