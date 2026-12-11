"""Plumbing checks on a tiny random model (CPU, under a minute). They check the machinery, not the mind.
    python tests/test_buddy.py [--ssai ../SelfSteeringAI]
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.request

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
ssai = sys.argv[sys.argv.index("--ssai") + 1] if "--ssai" in sys.argv else os.path.join(HERE, "..", "SelfSteeringAI")

from buddy.brain import load, ss_path  # noqa: E402
ss_path(ssai)
from buddy.gen import generate, gist_states  # noqa: E402
from buddy.mind import Mind, Config  # noqa: E402
from buddy.server import serve  # noqa: E402


class A:
    model, ssai, orl, device, dtype, smoke = "smoke", ssai, "/none", "cpu", "float32", True
    cache = tempfile.mkdtemp()


brain = load(A, say=lambda s: None)
ids = list(range(5, 40))

# 1. greedy generation without a push = the model's own argmax continuation
g = generate(brain, ids, 6, temp=0.0, rep_penalty=None, stop=set())
x = list(ids)
for t in g:
    with torch.no_grad():
        x.append(int(brain.model(input_ids=torch.tensor([x])).logits[0, -1].argmax()))
assert g == x[len(ids):], (g, x[len(ids):])
print("1. unpushed greedy generation = the model's own argmax: ok")

# 2. a push changes what is written; zero gain changes nothing
v = torch.randn(brain.model.config.hidden_size)
v = v / v.norm()
g0 = generate(brain, ids, 6, vec=v, gain=0.0, temp=0.0, rep_penalty=None, stop=set())
g1 = generate(brain, ids, 6, vec=v, gain=50.0, temp=0.0, rep_penalty=None, stop=set())
assert g0 == g and g1 != g
print("2. gain 0 changes nothing; a push changes the writing: ok")

# 2b. copy blocking: if its own earlier text is the block, it cannot write any 4-token run of it again
cont = generate(brain, ids, 12, temp=0.0, rep_penalty=None, stop=set())
again = generate(brain, ids, 12, temp=0.0, rep_penalty=None, stop=set(), no_repeat=4, block=ids + cont)
grams = lambda s_: {tuple(s_[i:i + 4]) for i in range(len(s_) - 3)}  # noqa: E731
assert not (grams(list(ids[-3:]) + again) & grams(ids + cont)), "copied a 4-gram it had already written"
assert again != cont
print("2b. with its notebook blocked, it does not write any 4-token run of it again: ok")

# 2c. min_tokens: it cannot end before it has written that much; info says whether it chose to end
first = cont[0]
info = {}
assert generate(brain, ids, 5, temp=0.0, rep_penalty=None, stop={first}, info=info) == [] and info["stopped"]
info = {}
g3 = generate(brain, ids, 5, temp=0.0, rep_penalty=None, stop={first}, min_tokens=3, info=info)
assert len(g3) >= 3 and first not in g3[:3]
print("2c. it cannot end before min_tokens, and reports when it chose to end: ok")

# 3. the gist of a text is the mean read-layer state minus the baseline; presence of a frame in itself = 1
G = gist_states(brain, ids, 10)
cfg = Config()
cfg.chunk, cfg.imagine, cfg.max_chunks, cfg.pace, cfg.reply_tokens = 8, 5, 2, 0.0, 8
d = tempfile.mkdtemp()
m = Mind(brain, cfg, d, say=lambda s: None)
assert abs(m._presence(G, G) - 1.0) < 1e-5
print("3. a frame is fully present in itself: ok")

# 4. thinking: thoughts accumulate, threads end and new ones begin, it returns to an old one
for _ in range(16):
    m.step()
st = m.snapshot()
assert len(m.thoughts) == 16
assert len(m.threads) >= 3, [t["status"] for t in m.threads]
assert any(t["status"] in ("unfinished", "exhausted") for t in m.threads)
print(f"4. 16 thoughts, {len(m.threads)} threads ({', '.join(t['status'] for t in m.threads)}): ok")

# 4b. a closed entry: the next thought opens a new dated entry, and the notebook is a document, not a chat turn
import re  # noqa: E402
m.entry_open = False
m.step()
assert re.search(r"\n\n\[\d{4}-\d\d-\d\d \d\d:\d\d\] ", m.notebook[-400:]), m.notebook[-200:]
assert m.thoughts[-1]["tokens"][0][0].startswith("[")
assert "LilBuddy's notebook" in brain.tok.decode(m._context()[:40])
print("4b. after an entry ends, the next thought opens a new dated entry: ok")

# 5. talking: ask gets a reply and starts a new thread; tell starts one without a reply
n_th = len(m.threads)
m.submit("ask", "What were you thinking about?")
m.step()
assert m.chat[-1]["role"] == "buddy" and m.chat[-2]["text"] == "What were you thinking about?"
assert len(m.threads) == n_th + 1 and m.threads[-1]["kind"] == "talk"
m.submit("tell", "A dragonfly predicts where its prey will be.")
m.step()
assert m.chat[-1].get("tell") and m.threads[-1]["kind"] == "told" and "dragonfly" in m.notebook
talk = [t for t in m.threads if t["kind"] == "talk"][-1]
assert talk["heard_words"] and talk["said_words"]
m.step()
assert m.threads[m.cur].get("now_words") is not None or m.cur is None
print("5. ask -> reply + new thread; tell -> no reply + new thread: ok")

# 5b. real events carry a mark it cannot write; conversations it writes itself are flagged as imagined
from buddy.mind import REAL, DIALOGUE  # noqa: E402
assert REAL + "heard" in m.notebook and REAL + "shown" in m.notebook
t0 = generate(brain, ids, 1, temp=0.0)[0]
assert generate(brain, ids, 1, temp=0.0, ban_seqs=[(ids[-1], t0)])[0] != t0          # full sequence: banned
assert generate(brain, ids, 1, temp=0.0, ban_seqs=[(ids[-1] + 1, t0)])[0] == t0      # other prefix: allowed
assert tuple(brain.tok.encode(REAL, add_special_tokens=False)) in set(m._ban_seqs())
assert DIALOGUE.search('[14:20] Anttti said, "what is your favorite food?" I answered: pasta')
assert not DIALOGUE.search("I keep thinking about how a dragonfly predicts the path of its prey.")
assert "Someone said" in m.notebook and "home computer" not in m.header and "nothing here needs fixing" in m.header
m.thoughts[-1]["dialogue"] = True
assert "imagined conversation" in m._reply_system() and m._chat_ids("hi")
nl = brain.tok.encode("\n", add_special_tokens=False)
if nl and brain.tok.decode(nl[-1:]).endswith("\n"):                    # after a newline: a banned opener is not written
    p_ = ids + nl[-1:]
    t1 = generate(brain, p_, 1, temp=0.0)[0]
    assert generate(brain, p_, 1, temp=0.0, line_start_bad={t1})[0] != t1
    assert generate(brain, ids[:-1] + [ids[-1]], 1, temp=0.0, line_start_bad={t0})[0] == t0 or \
        brain.tok.decode([ids[-1]]).endswith("\n")


class ByteTok:                                                          # a byte-level tokenizer that splits the mark
    def __init__(self):
        from buddy.mind import _unicode_to_bytes
        self.b2u = {v: k for k, v in _unicode_to_bytes().items()}
        self.vocab = {}

    def _t(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab))

    def encode(self, s, add_special_tokens=False):
        out = []
        for ch in s:
            bs = "".join(self.b2u[b] for b in ch.encode())
            out += [self._t(bs[:2]), self._t(bs[2:])] if len(bs) == 3 else [self._t(bs)]
        return out

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv[i] for i in ids]


class _B:
    tok = ByteTok()


mm = Mind.__new__(Mind)
mm.b = _B()
seqs = mm._ban_seqs()
assert all(len(q) == 1 or q[-1] == mm.b.tok.encode(REAL)[0] for q in seqs), seqs   # cut at the head, not the whole mark
assert (mm.b.tok.encode(REAL)[0],) in seqs
print("5b. only real events carry the mark; imagined conversations are flagged: ok")
assert DIALOGUE.search("❶ Antti's message: hello") and DIALOGUE.search("Ⅰ heard Antti and Claude talking")
br = brain.tok.encode("[", add_special_tokens=False)
if br and brain.tok.decode(br[-1:]).endswith("["):                       # after "[": a banned token is not written
    pb = ids + br[-1:]
    t2 = generate(brain, pb, 1, temp=0.0)[0]
    assert generate(brain, pb, 1, temp=0.0, after_bad=[("[", {t2})])[0] != t2
assert "thinking about earlier (" not in m.notebook                     # the return cue quotes, it no longer labels
print("5c. the mark is banned from its first committed piece; no bracket right after a newline: ok")

# 5d. it may speak on its own: the model's keep / tell / ask choice, rate-limited; an ask waits for the answer
act = m._choose(m._context())
assert set(act) == {"think", "tell", "ask"} and abs(sum(act.values()) - 1) < 0.01
real_choose = m._choose
m.cfg.act_gap, n_chat = 0, len(m.chat)
m._choose = lambda ids: {"think": 0.0, "tell": 1.0, "ask": 0.0}
m.step()
assert m.chat[-1].get("own") == "tell" and len(m.chat) == n_chat + 1 and REAL + "said" in m.notebook
assert m.thoughts[-1]["act"]["tell"] == 1.0
m._choose = lambda ids: {"think": 0.0, "tell": 0.0, "ask": 1.0}
m.step()
assert m.chat[-1].get("own") == "ask" and m.snapshot()["waiting"] and REAL + "asked" in m.notebook
n_th = len(m.thoughts)
assert m.step() is False and len(m.thoughts) == n_th and m.status == "waiting for an answer"
m.submit("ask", "my answer")
m.step()
assert not m.snapshot()["waiting"] and m.chat[-1]["role"] == "buddy" and m.chat[-2]["text"] == "my answer"
m._choose = lambda ids: {"think": 1.0, "tell": 0.0, "ask": 0.0}
n_chat = len(m.chat)
m.step()
assert len(m.chat) == n_chat                                            # it chose to keep thinking: nothing said
m._choose, m.cfg.act_gap = real_choose, Config.act_gap
print("5d. it chooses keep / tell / ask itself; tell speaks, ask waits for the answer: ok")

# 6. a message interrupts a thought mid-way
m.submit("ask", "hello")
toks = generate(brain, m._context(), 50, should_stop=lambda: not m.inbox.empty())
assert toks == []
m.step()
print("6. a waiting message stops the thought before it starts: ok")

# 7. it remembers its life across a restart
m.save()
m2 = Mind(brain, cfg, d, say=lambda s: None)
assert len(m2.threads) == len(m.threads) and m2.notebook == m.notebook[-200000:] and m2.cur == m.cur
assert torch.allclose(m2.D.cpu(), m.D.cpu())
print("7. restarted mind has the same threads, notebook and frame: ok")

# 8. the web server: page, state, say, control
srv = serve(m2, port=0)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"
assert b"LilBuddy" in urllib.request.urlopen(base + "/").read()
st = json.loads(urllib.request.urlopen(base + "/state").read())
assert {"frame", "thoughts", "threads", "chat", "status"} <= set(st)


def post(p, body):
    r = urllib.request.Request(base + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r).read())


assert post("/control", {"dose": 0.3, "think": False})["ok"] and m2.cfg.dose == 0.3 and not m2.thinking
assert post("/say", {"text": "hi", "mode": "ask"})["ok"] and not m2.inbox.empty()
srv.shutdown()
print("8. web server: page, state, say, control: ok")

# 8b. public mode: controls closed, messages rate-limited per visitor
import urllib.error  # noqa: E402
srv = serve(m2, port=0, public=True)
base = f"http://127.0.0.1:{srv.server_address[1]}"
threading.Thread(target=srv.serve_forever, daemon=True).start()
assert json.loads(urllib.request.urlopen(base + "/state").read())["public"] is True


def code(p, body):
    try:
        post(p, body)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


while not m2.inbox.empty():
    m2.inbox.get_nowait()
assert code("/control", {"think": True}) == 403 and not m2.thinking
assert code("/say", {"text": "x" * 5000}) == 200 and len(m2.inbox.get_nowait()[1]) == 600
assert code("/say", {"text": "again"}) == 429                           # same visitor, too soon
srv.shutdown()
print("8b. public mode: controls closed, long messages cut, one message per visitor per 20 s: ok")

# 9. a pack (export_pack.py) gives the same brain without the lens or caches
from buddy.pack import export  # noqa: E402
from buddy.brain import load_from_pack  # noqa: E402
pk = os.path.join(d, "t.pack.pt")
export(brain, "smoke", pk)
pb = load_from_pack(pk, say=lambda s: None, model=brain.model, tok=brain.tok)
H = torch.randn(3, brain.mu.shape[0])
assert torch.allclose(pb.reader.z(H), brain.reader.z(H), atol=1e-2)
assert pb.l_read == brain.l_read and pb.l_steer == brain.l_steer and abs(pb.hbar - brain.hbar) < 1e-6
assert torch.allclose(pb.R.cpu(), brain.R.cpu()) and torch.allclose(pb.mu.cpu(), brain.mu.cpu())
mp = Mind(pb, cfg, os.path.join(d, "pk"), say=lambda s: None)
mp.step()
assert mp.thoughts and mp.thoughts[-1]["concepts"]
print("9. a pack loads the same readout, rotation and baseline, and the mind runs on it: ok")
shutil.rmtree(d, ignore_errors=True)
print("all checks passed")
