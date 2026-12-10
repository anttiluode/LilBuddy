"""Sampling with a push, and reading gists. The push convention is SelfSteeringAI's: h_l = input of block l; the
vector is added at the steer layer to every position the model writes from (the prefix is run without its last
token, then every generated token comes out of a pushed position)."""
import torch

from ss.engine import fwd
from ss.model_io import resid_module, out_tensor, replace_out


@torch.no_grad()
def generate(brain, ids, n, vec=None, gain=0.0, temp=0.8, top_p=0.92, rep_penalty=1.1, stop=None, on_token=None,
             should_stop=None):
    """Up to n new tokens after ids. vec (d,) unit push at the steer layer, gain x mean |h|. temp 0 = greedy.
    on_token(token, gain) is called for each token; should_stop() is checked before each token (interruption)."""
    model, dev = brain.model, brain.dev
    stop = set(stop if stop is not None else brain.stops)
    st = {"push": None}

    def hook(m, i, o):
        if st["push"] is None:
            return o
        h = out_tensor(o).clone()
        h[:, -1, :] = h[:, -1, :] + st["push"].to(h.dtype)
        return replace_out(o, h)
    hk = resid_module(model, brain.l_steer).register_forward_hook(hook)
    out = []
    try:
        x = torch.tensor([ids], device=dev)
        _, past = fwd(model, x[:, :-1], None) if len(ids) > 1 else (None, None)
        cur = x[:, -1:]
        if vec is not None and gain > 0:
            st["push"] = (gain * brain.hbar) * vec.to(dev).float()
        for _ in range(n):
            if should_stop is not None and should_stop():
                break
            res, past = fwd(model, cur, past)
            lg = res.logits[0, -1].float()
            if rep_penalty and out:
                seen = torch.tensor(sorted(set(out[-64:])), device=dev)
                lg[seen] = torch.where(lg[seen] > 0, lg[seen] / rep_penalty, lg[seen] * rep_penalty)
            if temp <= 0:
                t = int(lg.argmax())
            else:
                p = torch.softmax(lg / temp, -1)
                sp, si = torch.sort(p, descending=True)
                keep = (sp.cumsum(0) - sp) < top_p
                sp = sp * keep
                t = int(si[torch.multinomial(sp / sp.sum(), 1)])
            if t in stop:
                break
            out.append(t)
            if on_token is not None:
                on_token(t, float(gain if st["push"] is not None else 0.0))
            cur = torch.tensor([[t]], device=dev)
    finally:
        hk.remove()
    return out


@torch.no_grad()
def gist_states(brain, ids, start, return_states=False):
    """Mean layer-read state over ids[start:] (unpushed), minus the topic-balanced baseline: the gist of that text."""
    st = {}
    hk = resid_module(brain.model, brain.l_read).register_forward_hook(
        lambda m, i, o: st.__setitem__("h", out_tensor(o)[0]))
    try:
        brain.model(input_ids=torch.tensor([ids], device=brain.dev), use_cache=False)
    finally:
        hk.remove()
    H = st["h"][start:].float()
    G = H.mean(0) - brain.mu.float()
    return (G, H) if return_states else G
