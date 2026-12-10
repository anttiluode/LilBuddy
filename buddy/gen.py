"""Sampling with a push, and reading gists. The push convention is SelfSteeringAI's: h_l = input of block l; the
vector is added at the steer layer to every position the model writes from (the prefix is run without its last
token, then every generated token comes out of a pushed position)."""
import torch

from ss.engine import fwd
from ss.model_io import resid_module, out_tensor, replace_out


@torch.no_grad()
def generate(brain, ids, n, vec=None, gain=0.0, temp=0.8, top_p=0.92, rep_penalty=1.1, stop=None, on_token=None,
             should_stop=None, no_repeat=0, block=None, bad=None, min_tokens=0, info=None, ban_seqs=None,
             line_start_bad=None, after_bad=None):
    """Up to n new tokens after ids. vec (d,) unit push at the steer layer, gain x mean |h|. temp 0 = greedy.
    on_token(token, gain) is called for each token; should_stop() is checked before each token (interruption).
    no_repeat = k: no k-token sequence that already occurs in `block` (token ids, e.g. its own notebook) or in what
    it has just written may be written again (blocks copying itself). bad: token ids that are never written.
    ban_seqs: token sequences it may never complete (the last token is banned whenever the text so far, prompt
    included, ends with the rest of it); used for the mark only real events carry.
    line_start_bad: token ids not allowed right after a newline (so it cannot open its own dated stamp).
    after_bad: [(suffix, token ids)]: those ids are not allowed right after a token ending with suffix
    (digits after "[": no bracketed date anywhere, not only at the start of a line).
    min_tokens: the stop tokens are not allowed before this many tokens. info (dict): info["stopped"] = True if it
    ended on a stop token (it chose to end), False if it ran to n or was interrupted."""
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
    seen_ng = {}
    k = int(no_repeat or 0)
    if k > 1 and block:
        b = list(block)
        for i in range(len(b) - k + 1):
            seen_ng.setdefault(tuple(b[i:i + k - 1]), set()).add(b[i + k - 1])
    hist = list(ids[-(k - 1):]) if k > 1 else []           # the text it is actually continuing
    bad = set(bad or ())
    seqs = []
    for q in ban_seqs or ():
        q = tuple(q)
        if len(q) == 1:
            bad.add(q[0])
        elif len(q) > 1:
            seqs.append(q)
    L = max((len(q) for q in seqs), default=1)
    tail = list(ids[-(L - 1):]) if L > 1 else []
    bad_t = torch.tensor(sorted(bad), device=dev) if bad else None
    rules = [(suf, torch.tensor(sorted(b_), device=dev)) for suf, b_ in (after_bad or ()) if b_]
    if line_start_bad:
        rules.append(("\n", torch.tensor(sorted(line_start_bad), device=dev)))
    prev = ids[-1] if ids else None
    stop_t = torch.tensor(sorted(stop), device=dev) if stop else None
    if info is not None:
        info["stopped"] = False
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
            if bad_t is not None:
                lg[bad_t] = -float("inf")
            if rules and prev is not None:
                pt = brain.tok.decode([prev])
                for suf, b_ in rules:
                    if pt.endswith(suf):
                        lg[b_] = -float("inf")
            for q in seqs:
                if len(tail) >= len(q) - 1 and tuple(tail[len(tail) - len(q) + 1:]) == q[:-1]:
                    lg[q[-1]] = -float("inf")
            if stop_t is not None and len(out) < min_tokens:
                lg[stop_t] = -float("inf")
            if k > 1 and len(hist) >= k - 1:
                ban = seen_ng.get(tuple(hist[-(k - 1):]))
                if ban:
                    lg[torch.tensor(sorted(ban), device=dev)] = -float("inf")
            if temp <= 0:
                t = int(lg.argmax())
            else:
                p = torch.softmax(lg / temp, -1)
                sp, si = torch.sort(p, descending=True)
                keep = (sp.cumsum(0) - sp) < top_p
                sp = sp * keep
                t = int(si[torch.multinomial(sp / sp.sum(), 1)])
            if t in stop:
                if info is not None:
                    info["stopped"] = True
                break
            out.append(t)
            prev = t
            if seqs:
                tail = (tail + [t])[-(L - 1):]
            if k > 1:
                if len(hist) >= k - 1:
                    seen_ng.setdefault(tuple(hist[-(k - 1):]), set()).add(t)
                hist.append(t)
            if on_token is not None:
                on_token(t, float(gain if st["push"] is not None else 0.0))
            cur = torch.tensor([[t]], device=dev)
    finally:
        hk.remove()
    return out


@torch.no_grad()
def next_logits(brain, ids):
    """The model's next-token logits after ids (no push, no cache kept)."""
    res, _ = fwd(brain.model, torch.tensor([ids], device=brain.dev), None)
    return res.logits[0, -1].float()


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
