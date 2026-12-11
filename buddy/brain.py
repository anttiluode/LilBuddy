"""Loading the model and the measured machinery LilBuddy runs on, from the sibling repos on disk:

    ../SelfSteeringAI            the code (ss/), its topic-balanced baseline and the layer-15 -> layer-9 rotation
                                 (runs/<model>/v2/baseline.pt, rotations.pt), if present
    ../OffsetResolvedJspaceLens  the offset-resolved J-lens (runs/<model>/slices.pt)

What is used, and what each piece was measured to do:
    J-lens readout at layer 15 (z-scored)   what the model is thinking about, as words (SelfSteeringAI's ear)
    gist = mean layer-15 state - baseline   the frame of a stretch of text (SelfSteeringAI v2's D15)
    rotation R, layer 15 -> layer 9 later-perp   carries a gist down into the "later" channel (held-out cos 0.27 -> 0.90)
    push unit(D R) at layer 9               keeps a thread through an interruption (68-88% vs 20%)
    a silent look-ahead                     sees a drift coming (48 tokens predicted the 100-token outcome 95%,
                                            InnerSpeech2 Build 3)
"""
import os
import sys

import torch


class Brain:
    """model, tokenizer, the J-lens reader, the rotation, and where to read and push."""

    def __init__(self, model, tok, reader, R, l_read, l_steer, hbar, mu, stops, say):
        self.model, self.tok, self.reader, self.R = model, tok, reader, R
        self.l_read, self.l_steer, self.hbar, self.mu = l_read, l_steer, hbar, mu
        self.dev = next(model.parameters()).device
        self.stops = stops
        self.say = say


def ss_path(path):
    path = os.path.abspath(path)
    if not os.path.isdir(os.path.join(path, "ss")):
        sys.exit(f"SelfSteeringAI not found at {path}. Clone it next to LilBuddy (or pass --ssai).")
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


class _Args:
    steer_frac, read_frac, readout_words, clean_words, rho, alpha = 0.33, 0.56, 30000, True, 0.8, 0.3


def load(a, say=print):
    """a: model, ssai, orl, device, dtype, cache, smoke."""
    ss_path(a.ssai)
    from ss import core, rotate as RT
    args = _Args()
    if a.smoke:
        from ss import smoke
        model, tok, sl, _ = smoke.setup()
        args.readout_words = 800
        tag = "smoke"
    else:
        from ss.model_io import load as load_model
        from ss.lens import load_slices
        tag = a.model.split("/")[-1]
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            sys.exit(f"No offset lens at {sp}. Clone OffsetResolvedJspaceLens next to LilBuddy and run it once "
                     f"(or pass --orl).")
        say(f"loading {a.model} ...")
        model, tok = load_model(a.model, a.device, a.dtype)
        sl = load_slices(sp)
    v2 = os.path.join(a.ssai, "runs", tag, "v2")
    own = os.path.join(a.cache, tag)
    os.makedirs(own, exist_ok=True)
    cache = v2 if os.path.exists(os.path.join(v2, "baseline.pt")) else own
    kit = core.Kit(model, tok, sl, args, say, cache_dir=cache)
    rp = os.path.join(v2, "rotations.pt")
    if not os.path.exists(rp):
        rp = os.path.join(own, "rotations.pt")
    if os.path.exists(rp):
        R = torch.load(rp, map_location="cpu")["later_perp"]["R"].float().to(kit.dev)
        say(f"rotation layer {kit.l_read} -> {kit.l_steer} later-perp: {rp}")
    else:
        say("fitting the layer-15 -> layer-9 rotation (once) ...")
        n = 150 if a.smoke else 6000
        fit_ids = kit.reader.ids[:n]
        r = RT.fit(kit.lens, kit.k_read, kit.k_steer, fit_ids, "later_perp")
        torch.save({"later_perp": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items()}}, rp)
        R = r["R"].float().to(kit.dev)
        say(f"  fitted on {n} words, cos {r['fit_raw']:.2f} -> {r['fit_cos']:.2f}; saved {rp}")
    kit.lens.drop()
    return Brain(model, tok, kit.reader, R, kit.l_read, kit.l_steer, kit.hbar, kit.hm_read, kit.stops, say)


def load_from_pack(path, say=print, model=None, tok=None, device="cpu", dtype="float32"):
    """Everything from a pack file (buddy/pack.py) plus the model from the hub: no lens, no baseline run."""
    from ss.model_io import load as load_model, stop_ids
    from .pack import read, PackReader
    p = read(path)
    if model is None and p["model"] == "smoke":                # the plumbing check: tiny random model
        from ss import smoke
        model, tok, _, _ = smoke.setup()
    if model is None:
        say(f"loading {p['model']} ({device}, {dtype}) ...")
        model, tok = load_model(p["model"], device, dtype)
    dev = next(model.parameters()).device
    reader = PackReader(p, dev)
    say(f"  pack {path}: read layer {p['l_read']}, push layer {p['l_steer']}, {len(reader.ids)} readout words")
    return Brain(model, tok, reader, p["R"].float().to(dev), p["l_read"], p["l_steer"], p["hbar"],
                 p["mu_read"].to(dev), stop_ids(tok), say)
