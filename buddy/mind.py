"""LilBuddy's mind: a frozen Qwen that keeps thinking between messages, in a private notebook, holding a frame.

The loop, one "thought" (a chunk of ~40 tokens) at a time, while nobody is talking to it:

    frame      the gist of the current thread: mean layer-15 state of the text that started it, minus the
               topic-balanced baseline (SelfSteeringAI v2's D15). Shown as words through the J-lens. It drifts slowly
               with each thought that stays on it (D <- 0.85 D + 0.15 gist): it changes less than its contents.
    foresee    before each thought, imagine the next 24 tokens silently (greedy, unsteered, discarded) and measure how
               much of the frame is in them: presence p = <gist(imagined), D> / <D, D>  (1 = as present as when the
               thread began).
    steer      if the foreseen future is drifting (p < 0.6), write this thought with a push along unit(D R) at layer 9
               (the rotation into the "later" channel), gain = dose * clip(1 - p / 0.6, 0, 1). Otherwise no push.
               Foresight decides WHEN, the frame decides WHAT, the rotation decides HOW (InnerSpeech2 Build 3).
    write      sample the thought (temperature 0.8). Tokens are shown shaded by the push they were written under.
    read       its active concepts: the top J-lens words of the thought it just wrote.
    move on    rules, not learned (stated plainly, because this is the unsolved part):
                 a thread is EXHAUSTED when it loops (3-gram repeats > 25%) or nothing new comes (active concepts
                 overlap > 80% with the previous thought, three times in a row); it is put aside UNFINISHED after
                 max_chunks thoughts. Then the mind WANDERS (two thoughts, no push, hotter sampling) and a new thread
                 starts from where the wandering went. Every third new thread instead RETURNS to an unfinished one
                 (the least revisited, oldest first): a cue line, and that thread's stored frame is pushed again.

When someone speaks (Config.user names them; by default it does not know who it is talking to):
    ask   the thinking stops mid-thought, it answers in the chat. Its system prompt holds its current frame, its last
          private thoughts and its unfinished threads, so "what were you thinking about?" has a true answer. The
          exchange is then written into the notebook and becomes a new thread.
    tell  the text is written into the notebook as something it was shown (no reply) and becomes a new thread.

The notebook is a plain document of dated entries, not one endless chat reply. Qwen is trained to end its turn, and
inside a reply that never closes it kept saying goodbye ("Okay... I think this is it"). Now, when it chooses to end
(the end-of-turn token), the entry closes and its next thought opens a new dated entry.

Everything persists in state/ (notebook, chat, threads and their frames, a plain-text diary), so it remembers its
life across restarts.
"""
import json
import os
import queue
import re
import re
import threading
import time

import torch

from .gen import generate, gist_states, next_logits

REAL = "\u27e6"      # ⟦ : only real events (what was said to it or shown to it) carry it; the model may never write it


def _unicode_to_bytes():
    """The byte-level BPE alphabet (GPT-2 / Qwen): token character -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _snippet(text, n=12):
    """The first n words of a text, plain: how a thread is named in its own notebook."""
    w = re.sub(r"\s+", " ", re.sub(r"[\[\]\u27e6\u27e7\"]", "", text)).strip().split(" ")
    return " ".join(w[:n]) + ("..." if len(w) > n else "")


def persona(user=""):
    who = (f"You are talking with {user}." if user else
           "You do not know who you are talking with unless they tell you.")
    return ("You are LilBuddy, a small AI made by Antti and Claude: a frozen Qwen model with a private notebook and a "
            "frame of mind that persists between messages. You live in your notebook; nothing needs fixing. You keep "
            "thinking on your own between messages. " + who + " Be warm, plain and honest. Do not claim feelings or "
            "abilities you do not have, and do not recite that you have none either: if you do not know what is going "
            "on in you, say that you do not know.")


def notebook_header(user=""):
    """The first lines of the notebook: where it is, that it may stay with a thought, and which memories are real.
    (It used to say it lived on a home computer, and it woke up doing tech support: viruses, passwords.)"""
    return ("LilBuddy's notebook\n\nI am LilBuddy, a small AI made by Antti and Claude. I live in this notebook. It "
            "is my home, and nothing here needs fixing. I write down whatever I am thinking, one dated entry after "
            "another. Nobody else reads it. I can stay with a thought as long as I like; coming back to the same "
            "thought is fine. Sometimes someone talks to me. Entries that begin with " + REAL + "heard\u27e7, " + REAL + "shown\u27e7, " + REAL +
            "said\u27e7 or " + REAL + "asked\u27e7 really happened; everything else is my own thinking, and any "
            "conversation I write here myself is imagined.\n")


def dialogue_re(user=""):
    """A thought in which someone speaks to it. The model wrote it, so the conversation is imagined."""
    names = [r"An{1,3}t{1,3}i{1,3}\w*", "someone", "the user", "my visitor"]
    if user:
        names.append(re.escape(user))
    who = "(" + "|".join(names) + ")"
    return re.compile(r"\b" + who + r"('s)?\W{0,3}\s*(said|says|asked|replied|told me|wrote|showed|shows|message|words|:)"
                      r"|\bheard " + who + r"|\bI (answered|replied)\b", re.I)


NOTEBOOK_HEADER = notebook_header()
DIALOGUE = dialogue_re()
NOTEBOOK_PROMPT = ("This is your private notebook. Nobody else reads it. Write your own thoughts in the first person, "
                   "plainly, one after another, following whatever is on your mind.")


class Config:
    chunk = 40            # tokens per thought
    imagine = 24          # tokens of silent look-ahead
    dose = 0.6            # max push, x mean |h| at the push layer
    rho = 0.6             # foreseen presence below which it steers
    beta = 0.15           # frame drift per on-frame thought
    temp = 0.8
    wander_temp = 1.05
    top_p = 0.92
    max_chunks = 10       # thoughts before a thread is put aside
    wander_chunks = 2
    return_every = 3      # every n-th new thread returns to an old one
    notebook_tokens = 700 # notebook context kept for thinking
    pace = 1.0            # seconds between thoughts
    reply_tokens = 220
    no_repeat = 6         # no 6-token sequence from its own notebook / earlier replies may be written again
    reply_no_repeat = 10  # replies: only longer copies are blocked (at 6, "a sense of" was banned and it wrote "a sense của")
    habit = 0.1           # how fast its habit (running mean of its thought gists) follows it
    wander_tokens = 200   # notebook context while wandering (short: less of the old thread to copy)
    switch_tokens = 160   # notebook context for the first thoughts of a new or returning thread, so its frame can win
    switch_chunks = 2     # (with the full 700-token tail the previous topic outvoted the push)
    label_floor = 1.0     # labels: word sd floored at this x its median (z against an encyclopedic baseline made
                          # rare slang and foreign pieces win: 'cazzo', 'Pornhub')
    user = ""             # name of the person who talks to it ("" = it does not know; notes say "Someone")
    speak = True          # after each thought it may choose to tell or ask something on its own
    act_min = 0.5         # ...only if that choice gets at least this share of keep / tell / ask
    act_gap = 8           # ...and at least this many thoughts after the last message either way
    act_lift = 0.15       # ...and stands this far above its own running average (it leaned to 'ask' all the time:
                          # 0.4-0.7 on ordinary thoughts, so without this the rate limit decided, not the thought)
    ask_wait = 300        # seconds it waits for an answer to its question before it thinks on
    act_tokens = 90       # length of an unprompted message


def rep3(toks):
    if len(toks) < 4:
        return 0.0
    grams = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    seen, r = set(), 0
    for g in grams:
        r += g in seen
        seen.add(g)
    return r / len(grams)


class Mind:
    def __init__(self, brain, cfg=None, state_dir="state", say=print):
        self.b, self.cfg, self.dir, self.say = brain, cfg or Config(), state_dir, say
        self.header = notebook_header(self.cfg.user)
        self.dialogue = dialogue_re(self.cfg.user)
        self.who = self.cfg.user or "Someone"
        os.makedirs(state_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.inbox = queue.Queue()
        self.thinking = True
        self.foresight = True
        self.status = "starting"
        self.notebook = ""                 # the private text, all of it (only the tail is used as context)
        self.thoughts = []                 # [{id, thread, tokens:[(text, gain)], presence_foreseen, presence, gain,
                                           #   concepts, imagined, kind}]
        self.chat = []                     # [{role, text}]
        self.threads = []                  # [{id, label, words, status, chunks, started}]
        self.frames = {}                   # thread id -> D (cpu tensor)
        self.cur = None                    # current thread id
        self.D = None                      # current frame (device tensor)
        self.prev_concepts = None
        self.prev_G = None
        self.habit = None                  # running mean of its own thought gists (what it usually thinks)
        self.stale = 0
        self.wander_left = 0
        self.new_threads = 0
        self.since_talk = 0                # thoughts since the last message either way
        self.waiting_until = 0.0           # it asked something and waits for the answer until then
        self.act_mean = {"think": 1 / 3, "tell": 1 / 3, "ask": 1 / 3}   # its usual keep / tell / ask shares
        self.live = []                     # tokens of the thought being written now
        self.live_kind = ""
        self.imagined_live = ""
        self._stop = threading.Event()
        self.load()
        if self.D is None:
            self._open_thread("(waking up)", self._gist_text(self.notebook[-2000:] or "A new day in my notebook. I can think about whatever I like."),
                              kind="new")
        self.status = "idle"

    # ------------------------------------------------------------------ public API (thread-safe)
    def submit(self, kind, text):
        text = (text or "").strip()
        if text:
            self.inbox.put((kind, text))

    def control(self, **kw):
        with self.lock:
            if "think" in kw:
                self.thinking = bool(kw["think"])
            if "foresight" in kw:
                self.foresight = bool(kw["foresight"])
            if "speak" in kw:
                self.cfg.speak = bool(kw["speak"])
            for k in ("dose", "pace", "rho"):
                if k in kw:
                    setattr(self.cfg, k, float(kw[k]))

    def snapshot(self, n_thoughts=40):
        with self.lock:
            cur = next((t for t in self.threads if t["id"] == self.cur), None)
            last = self.thoughts[-1] if self.thoughts else {}
            return {
                "status": self.status, "thinking": self.thinking, "foresight": self.foresight,
                "dose": self.cfg.dose, "pace": self.cfg.pace, "rho": self.cfg.rho, "user": self.cfg.user,
                "speak": self.cfg.speak, "waiting": self.waiting_until > time.time(),
                "frame": {"label": cur["label"] if cur else "", "words": cur["words"] if cur else [],
                          "now": (cur or {}).get("now_words") or [], "heard": (cur or {}).get("heard_words") or [],
                          "said": (cur or {}).get("said_words") or [],
                          "thread": self.cur, "chunks": cur["chunks"] if cur else 0},
                "presence_foreseen": last.get("presence_foreseen"), "presence": last.get("presence"),
                "gain": last.get("gain"), "concepts": last.get("concepts", []),
                "thoughts": self.thoughts[-n_thoughts:], "live": list(self.live), "live_kind": self.live_kind,
                "imagined_live": self.imagined_live,
                "threads": list(self.threads), "chat": self.chat[-30:],
            }

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------ the loop
    def _run(self):
        while not self._stop.is_set():
            try:
                worked = self.step()
            except Exception as e:                       # keep living; show the error
                self.say(f"[mind] error: {e!r}")
                with self.lock:
                    self.status = f"error: {e}"
                time.sleep(2)
                continue
            if not worked:
                time.sleep(0.2)
            elif self.inbox.empty():
                time.sleep(self.cfg.pace)

    def step(self):
        """One unit of work: answer a message if there is one, else one thought (if thinking is on)."""
        try:
            kind, text = self.inbox.get_nowait()
        except queue.Empty:
            kind = None
        if kind == "ask":
            self._reply(text)
            return True
        if kind == "tell":
            self._told(text)
            return True
        if self.waiting_until > time.time():
            with self.lock:
                self.status = "waiting for an answer"
            return False
        if self.thinking:
            self._think()
            return True
        with self.lock:
            self.status = "resting"
        return False

    # ------------------------------------------------------------------ thinking
    def _bad(self):
        """Tokens it never writes: the thinking tags (Qwen restarts its answer with </think> when it feels done) and
        the start of a chat turn (the notebook is a document, not a chat)."""
        if not hasattr(self, "_bad_ids"):
            out = set()
            for s_ in ("<think>", "</think>", "<|im_start|>"):
                try:
                    i = self.b.tok.convert_tokens_to_ids(s_)
                    if isinstance(i, int) and i >= 0 and i != getattr(self.b.tok, "unk_token_id", None):
                        out.add(i)
                except Exception:
                    pass
            self._line_start_bad()
            self._bad_ids = out | self._esc
        return self._bad_ids

    def _ban_seqs(self):
        """The real-event mark: the model can never write it, so it cannot forge a memory of something that was said
        to it. Byte-level tokenizers spell the mark in pieces, and banning only the whole spelling let it write the
        first piece and then something else ("��shown⟧"), which reads as a mark. So the ban starts at the shortest
        piece that already commits to the mark's first two bytes (that blocks the rare U+27C0-27FF brackets and
        arrows too, which a notebook does not need)."""
        if not hasattr(self, "_seqs"):
            tok, out = self.b.tok, set()
            inv = _unicode_to_bytes()
            head = REAL.encode("utf-8")[:2]
            for pre in ("", " ", "\n", "\n\n", "] "):
                base = tok.encode(pre, add_special_tokens=False) if pre else []
                ids = tok.encode(pre + REAL, add_special_tokens=False)
                if ids[:len(base)] == base and len(ids) > len(base):
                    ids = ids[len(base):]
                if not ids:
                    continue
                cut = len(ids)
                try:                                         # byte-level BPE: find where the mark's head is complete
                    acc = b""
                    for k, t in enumerate(tok.convert_ids_to_tokens(ids)):
                        acc += bytes(inv[ch] for ch in t)
                        if head in acc:
                            cut = k + 1
                            break
                except Exception:
                    pass
                out.add(tuple(ids[:cut]))
            self._seqs = sorted(out)
        return self._seqs

    def _digits(self):
        """Digit tokens: not allowed right after "[", so no bracketed date anywhere (it wrote **[2104-06-03 15:24]**
        to get round the line-start rule)."""
        if not hasattr(self, "_dig"):
            self._line_start_bad()
        return self._dig

    def _line_start_bad(self):
        """Tokens that open a bracket. At the start of a line they would begin a stamp: only the code dates entries.
        (It began writing its own stamps, [2031-07-15], [2039], and ended up writing nothing else.)"""
        if not hasattr(self, "_lsb"):
            tok, out = self.b.tok, set()
            n = getattr(tok, "vocab_size", None) or len(tok)
            dig, esc = set(), set()
            for i in range(n):
                try:
                    d = tok.decode([i])
                except Exception:
                    continue
                if d.lstrip(" ").startswith("["):
                    out.add(i)
                if d.strip() and d.strip()[0].isdigit():
                    dig.add(i)
                if "\x1b" in d:
                    esc.add(i)                               # terminal colour codes (it wrote \x1b[32mAntti\x1b[0m said)
            self._lsb, self._dig, self._esc = out, dig, esc
        return self._lsb

    def _context(self, tail_tokens=None):
        """The notebook as a plain document (no chat turn, so there is no reply to finish): a short header, then the
        tail of its dated entries, as token ids."""
        tok = self.b.tok
        tail = self.notebook
        ids = tok.encode(tail, add_special_tokens=False) if tail else []
        n_keep = tail_tokens or self.cfg.notebook_tokens
        if len(ids) > n_keep:
            tail = tok.decode(ids[-n_keep:])
            m = re.search(r"[.!?\n]\s", tail)                 # start at a sentence boundary
            if m and m.end() < len(tail) // 2:
                tail = tail[m.end():]
        return tok.encode(self.header + tail, add_special_tokens=False)

    def _entry_stamp(self):
        # the full date: with only the time it wrote a date line itself, and invented one (1976-03-25, 12-04-2105)
        return f"\n\n[{time.strftime('%Y-%m-%d %H:%M')}] "

    def _push_vec(self, D):
        from ss.lens import unit
        return unit(D.float() @ self.b.R)

    def _presence(self, G, D):
        return float((G * D).sum() / (D * D).sum().clamp_min(1e-12))

    def _think(self):
        c = self.cfg
        wandering = self.wander_left > 0
        stamp = ""
        if not getattr(self, "entry_open", False):          # the last entry ended: begin a new, dated one
            stamp = self._entry_stamp()
            with self.lock:
                self.notebook += stamp
                self.entry_open = True
            self._diary(stamp)
        fresh = getattr(self, "fresh", 0) > 0 and not wandering
        ctx = self._context(c.wander_tokens if wandering else (c.switch_tokens if fresh else None))
        if fresh:
            self.fresh -= 1
        nr = dict(no_repeat=c.no_repeat, block=ctx, bad=self._bad(), ban_seqs=self._ban_seqs(),
                  line_start_bad=self._line_start_bad(), after_bad=[("[", self._digits())])
        # foresee: a silent, unsteered look-ahead, thrown away
        pf, imagined = None, ""
        gain = 0.0
        if self.foresight and not wandering:
            with self.lock:
                self.status = "foreseeing"
            im = generate(self.b, ctx, c.imagine, temp=0.0, should_stop=lambda: not self.inbox.empty(), **nr)
            if im:
                G = gist_states(self.b, ctx + im, len(ctx))
                pf = self._presence(G, self.D)
                imagined = self.b.tok.decode(im)
                gain = c.dose * max(0.0, min(1.0, 1.0 - pf / c.rho)) if pf < c.rho else 0.0
            with self.lock:
                self.imagined_live = imagined
        # write the thought
        vec = self._push_vec(self.D) if gain > 0 else None
        with self.lock:
            self.status = "wandering" if wandering else ("steering back" if gain > 0 else "thinking")
            self.live, self.live_kind = [], self.status

        def on_tok(t, g):
            with self.lock:
                self.live.append((self.b.tok.decode([t]), g))
        info = {}
        toks = generate(self.b, ctx, c.chunk, vec=vec, gain=gain, temp=c.wander_temp if wandering else c.temp,
                        top_p=c.top_p, on_token=on_tok, should_stop=lambda: not self.inbox.empty(),
                        min_tokens=8 if stamp else 0, info=info, **nr)
        if info.get("stopped"):
            self.entry_open = False                          # it chose to end the entry: next thought opens a new one
        if not toks:
            with self.lock:
                self.live = []
            return
        text = self.b.tok.decode(toks)
        G, H = gist_states(self.b, ctx + toks, len(ctx), return_states=True)
        p = self._presence(G, self.D)
        concepts = self._words(H, 10)
        r3 = rep3(toks)
        novelty = 1.0 if self.prev_concepts is None else \
            1 - len(set(concepts) & set(self.prev_concepts)) / max(1, len(set(concepts) | set(self.prev_concepts)))
        self.prev_concepts = concepts
        same = None if self.prev_G is None else float((G * self.prev_G).sum() / (G.norm() * self.prev_G.norm() + 1e-9))
        self.prev_G = G
        self.habit = G.clone() if self.habit is None else (1 - c.habit) * self.habit + c.habit * G
        with self.lock:
            self.notebook += text
            th = next(t for t in self.threads if t["id"] == self.cur)
            if not wandering:
                th["chunks"] += 1
                if not th.get("snippet"):
                    th["snippet"] = _snippet(text)
            self.thoughts.append({"id": len(self.thoughts), "thread": None if wandering else self.cur,
                                  "kind": self.live_kind,
                                  "tokens": ([(stamp.strip() + " ", 0.0)] if stamp else []) +
                                            [(self.b.tok.decode([t]), round(gain, 3)) for t in toks],
                                  "ended_entry": bool(info.get("stopped")),
                                  "dialogue": bool(self.dialogue.search(text)),
                                  "presence_foreseen": None if pf is None else round(pf, 3),
                                  "presence": round(p, 3), "gain": round(gain, 3), "concepts": concepts,
                                  "imagined": imagined, "rep3": round(r3, 3), "novelty": round(novelty, 3),
                                  "sameness": None if same is None else round(same, 3)})
            self.live = []
            if not wandering and p > 0.5:
                self.D = (1 - c.beta) * self.D + c.beta * G        # the frame changes less than its contents
        now = self._label(self.D)
        with self.lock:
            th["now_words"] = now
        self._diary(text)
        # keep thinking, or tell / ask something? The model chooses; the code only rate-limits it.
        act = self._choose(ctx + toks)
        with self.lock:
            self.thoughts[-1]["act"] = act
        self.since_talk += 1
        pick = max(act, key=act.get)
        lift = act[pick] - self.act_mean[pick]
        self.act_mean = {k: 0.9 * self.act_mean[k] + 0.1 * act[k] for k in act}
        if c.speak and pick != "think" and act[pick] >= c.act_min and lift >= c.act_lift and \
                self.since_talk >= c.act_gap:
            self._speak(pick)
        # move on?
        if wandering:
            self.wander_left -= 1
            if self.wander_left == 0:
                self._after_wander(G)
        else:
            self.stale = self.stale + 1 if novelty < 0.2 else 0
            th = next(t for t in self.threads if t["id"] == self.cur)
            if r3 > 0.25 or self.stale >= 3:
                self._end_thread("exhausted")
                self.wander_left = c.wander_chunks
            elif th["chunks"] >= c.max_chunks:
                self._end_thread("unfinished")
                self.wander_left = c.wander_chunks
        self.save()

    def _after_wander(self, G):
        """A new thread starts where the wandering went, or (every return_every-th time) an old one comes back."""
        self.new_threads += 1
        old = [t for t in self.threads if t["status"] == "unfinished"]
        if old and self.new_threads % self.cfg.return_every == 0:
            t = min(old, key=lambda x: (x.get("returns", 0), x["id"]))     # the least revisited, oldest first
            # a plain line from the thread itself: the lens label used to go here, and its noise went into the text
            snip = t.get("snippet")
            cue = self._entry_stamp() + ("Coming back to something I was thinking about earlier: " +
                                         (f'"{snip}" ' if snip else ""))
            with self.lock:
                self.notebook += cue
                self.entry_open = True
                t["status"] = "active"
                t["returns"] = t.get("returns", 0) + 1
                self.cur = t["id"]
                self.D = self.frames[t["id"]].to(self.b.dev)
                self.prev_concepts, self.stale = None, 0
                self.fresh = self.cfg.switch_chunks
            self._diary(cue)
            return
        self._open_thread(None, G, kind="new")

    # ------------------------------------------------------------------ threads
    def _words(self, H, K):
        """Top J-lens words of states H (n, d): mean z over H, but with each word's sd floored at label_floor x the
        median sd (SelfSteeringAI floors at 0.5 x median for steering; for reading, rare words with tiny baseline
        variance otherwise dominate)."""
        r = self.b.reader
        if not hasattr(self, "_sd_lab"):
            self._sd_lab = r.sd.clamp_min(self.cfg.label_floor * r.sd.median())
        zm = ((r.raw(H.to(r.V.device)) - r.mu) / self._sd_lab).mean(0)
        return [r.words[int(i)] for i in torch.topk(zm, K)[1]]

    def _label(self, D):
        """The frame as words: the J-lens words of the frame minus its habit (what it usually thinks about, so the
        shared 'first-person notebook' voice does not fill every label), on top of the baseline."""
        if self.habit is not None:
            D = D - self.habit.to(D.device)
        return self._words((self.b.mu + D)[None].float(), 6)

    def _open_thread(self, label, G, kind):
        words = self._label(G)
        with self.lock:
            tid = len(self.threads)
            self.threads.append({"id": tid, "label": label or ", ".join(words[:4]), "words": words,
                                 "status": "active", "chunks": 0, "started": time.strftime("%H:%M"), "kind": kind})
            self.cur = tid
            self.D = G.to(self.b.dev)
            self.frames[tid] = G.detach().cpu()
            self.prev_concepts, self.stale = None, 0
            self.fresh = self.cfg.switch_chunks

    def _end_thread(self, status):
        with self.lock:
            for t in self.threads:
                if t["id"] == self.cur:
                    t["status"] = status
                    self.frames[t["id"]] = self.D.detach().cpu()

    def _gist_text(self, text):
        from ss.model_io import build
        tok = self.b.tok
        start = len(tok.encode(self.header, add_special_tokens=False))
        ids = tok.encode(self.header + text, add_special_tokens=False)
        return gist_states(self.b, ids, min(start, len(ids) - 1))

    # ------------------------------------------------------------------ talking
    def _choose(self, ids):
        """Keep thinking, tell, or ask: the model's own next-word choice after a note to itself (the note is not
        written into the notebook). Returns the three shares, which sum to 1."""
        tok = self.b.tok
        who = self.cfg.user or "the person who talks to me"
        opts = {"think": "keep thinking quietly", "tell": f"tell {who} about this", "ask": f"ask {who} something"}
        if not hasattr(self, "_act_ids"):
            self._act_ids = {k: tok.encode(" " + o.split()[0], add_special_tokens=False)[0] for k, o in opts.items()}
        tot = torch.zeros(3)
        for order in (("think", "tell", "ask"), ("ask", "tell", "think")):     # both orders: no favourite by position
            cue = (f"\n\n(A note to myself: should I {opts[order[0]]}, {opts[order[1]]}, or {opts[order[2]]}? "
                   f"I will")
            lg = next_logits(self.b, list(ids) + tok.encode(cue, add_special_tokens=False))
            tot += torch.softmax(torch.stack([lg[i] for i in self._act_ids.values()]), 0).cpu()
        return {k: round(float(p) / 2, 3) for k, p in zip(self._act_ids, tot)}

    def _speak(self, kind):
        """It chose to tell or ask: a short message in the chat, written as a real event in its notebook."""
        tok, who = self.b.tok, self.cfg.user or "the person"
        task = (f"You decided, on your own, to tell {who} something about what you were just thinking. Say it in one "
                f"to three plain sentences." if kind == "tell" else
                f"You decided, on your own, to ask {who} one short question about what you were just thinking. "
                f"Write only the question.")
        with self.lock:
            self.status = "telling" if kind == "tell" else "asking"
            history = list(self.chat[-8:])
            self.chat.append({"role": "buddy", "text": "", "t": time.strftime("%H:%M"), "own": kind})

        def on_tok(t, g):
            with self.lock:
                self.chat[-1]["text"] += tok.decode([t])
        msgs = [{"role": "system", "content": self._reply_system(task)}] + \
               [{"role": "user" if c_["role"] == "user" else "assistant", "content": c_["text"]} for c_ in history]
        prior = " ".join(c_["text"] for c_ in history if c_["role"] == "buddy")[-4000:] + " " + self.notebook[-4000:]
        toks = generate(self.b, self._template(msgs), self.cfg.act_tokens, temp=0.7, top_p=0.9, on_token=on_tok,
                        stop=self.b.stops, no_repeat=self.cfg.reply_no_repeat,
                        block=tok.encode(prior, add_special_tokens=False), bad=self._bad(), ban_seqs=self._ban_seqs())
        text = tok.decode(toks).strip()
        with self.lock:
            self.chat[-1]["text"] = text
            verb = "said\u27e7 I told" if kind == "tell" else "asked\u27e7 I asked"
            note = self._entry_stamp() + REAL + f'{verb} {who.lower() if who == "the person" else who}: "{text[:300]}"'
            self.notebook += note
            self.entry_open = False
            self.since_talk = 0
            if kind == "ask":
                self.waiting_until = time.time() + self.cfg.ask_wait
        self._diary(note)

    def _template(self, msgs):
        tok = self.b.tok
        if getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
            try:
                s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
            except TypeError:
                s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        else:
            s = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in msgs) + "Assistant: "
        return tok.encode(s, add_special_tokens=False)

    def _reply_system(self, task=None):
        """The reply's system prompt. Only the chat is real; a conversation it wrote in its notes is marked imagined."""
        cur = next((t for t in self.threads if t["id"] == self.cur), None)
        recent = " ".join(("(imagined conversation, it did not happen) " if th.get("dialogue") else "") +
                          "".join(t_ for t_, _ in th["tokens"]).strip()[-220:] for th in self.thoughts[-2:])
        unfinished = [t["label"] for t in self.threads if t["status"] == "unfinished"][-5:]
        system = (persona(self.cfg.user) + "\n\nYour current frame of mind: " + (cur["label"] if cur else "none") +
                  "\nYour most recent private thoughts (only you can see these unless you share them): "
                  + (recent or "none yet") +
                  "\nThreads you left unfinished: " + ("; ".join(unfinished) if unfinished else "none") +
                  "\nOnly this chat is what was really said to you. Conversations in your notes that are not in "
                  "this chat were imagined by you; never treat them as things that were said." +
                  "\n" + (task or "Answer the person in this chat directly and freshly.") +
                  " Do not recite your notes or repeat your earlier replies; "
                  "mention your thoughts only if he asks or they help.")
        return system

    def _chat_ids(self, msg):
        tok = self.b.tok
        msgs = [{"role": "system", "content": self._reply_system()}]
        for c in self.chat[-8:]:
            msgs.append({"role": "user" if c["role"] == "user" else "assistant", "content": c["text"]})
        msgs.append({"role": "user", "content": msg})
        if getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
            try:
                s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
            except TypeError:
                s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        else:
            s = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in msgs) + "Assistant: "
        return tok.encode(s, add_special_tokens=False)

    def _reply(self, msg):
        with self.lock:
            self.waiting_until, self.since_talk = 0.0, 0
            self.chat.append({"role": "user", "text": msg, "t": time.strftime("%H:%M")})
            self.chat.append({"role": "buddy", "text": "", "t": time.strftime("%H:%M")})
            self.status = "replying"
            self.live = []

        def on_tok(t, g):
            with self.lock:
                self.chat[-1]["text"] += self.b.tok.decode([t])
        tok = self.b.tok
        prior = " ".join(c["text"] for c in self.chat[:-1] if c["role"] == "buddy")[-4000:] + " " + self.notebook[-4000:]
        toks = generate(self.b, self._chat_ids(msg), self.cfg.reply_tokens, temp=0.7, top_p=0.9, on_token=on_tok,
                        stop=self.b.stops, no_repeat=self.cfg.reply_no_repeat,
                        block=tok.encode(prior, add_special_tokens=False), bad=self._bad(), ban_seqs=self._ban_seqs())
        reply = self.b.tok.decode(toks).strip()
        with self.lock:
            self.chat[-1]["text"] = reply
        note = self._entry_stamp() + REAL + f'heard\u27e7 {self.who} said: "{msg[:300]}" I answered: "{reply[:300]}"'
        # the thread's label reads the whole exchange; these read the two halves apart, so you can see whether a
        # word in the label came from what it was told or from what it said
        split = {"heard_words": self._label(self._gist_text(f'{self.who} said: "{msg[:300]}"')),
                 "said_words": self._label(self._gist_text(f'I answered: "{reply[:300]}"'))}
        self._enter(note, label=None, kind="talk", extra=split)

    def _told(self, text):
        with self.lock:
            self.waiting_until, self.since_talk = 0.0, 0
            self.chat.append({"role": "user", "text": text, "t": time.strftime("%H:%M"), "tell": True})
        note = self._entry_stamp() + REAL + f'shown\u27e7 {self.who} showed me: "{text[:600]}"'
        self._enter(note, label=None, kind="told")

    def _enter(self, note, label, kind, extra=None):
        """New input enters the notebook and starts a thread from it (the old thread is put aside unfinished)."""
        self._end_thread("unfinished")
        with self.lock:
            self.notebook += note
            self.wander_left = 0
            self.entry_open = False                          # its next thought is a new entry about this
        self._diary(note)
        ctx = self._context()
        n = len(self.b.tok.encode(note, add_special_tokens=False))
        G = gist_states(self.b, ctx, max(1, len(ctx) - n))
        self._open_thread(label, G, kind)
        with self.lock:
            self.threads[-1]["snippet"] = _snippet(note.split("\u27e7", 1)[-1])
        if extra:
            with self.lock:
                self.threads[-1].update(extra)
        self.save()

    # ------------------------------------------------------------------ persistence
    def _diary(self, text):
        with open(os.path.join(self.dir, "diary.txt"), "a", encoding="utf-8") as f:
            f.write(text)

    def save(self):
        with self.lock:
            st = {"notebook": self.notebook[-200000:], "chat": self.chat[-500:], "threads": self.threads,
                  "thoughts": self.thoughts[-300:], "cur": self.cur, "new_threads": self.new_threads}
            frames = {k: v for k, v in self.frames.items()}
            D = None if self.D is None else self.D.detach().cpu()
        tmp = os.path.join(self.dir, "mind.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f)
        os.replace(tmp, os.path.join(self.dir, "mind.json"))
        torch.save({"frames": frames, "D": D}, os.path.join(self.dir, "frames.pt"))

    def load(self):
        p = os.path.join(self.dir, "mind.json")
        if not os.path.exists(p):
            return
        st = json.load(open(p, encoding="utf-8"))
        self.notebook, self.chat, self.threads = st["notebook"], st["chat"], st["threads"]
        self.thoughts, self.cur, self.new_threads = st.get("thoughts", []), st["cur"], st.get("new_threads", 0)
        fp = os.path.join(self.dir, "frames.pt")
        if os.path.exists(fp):
            f = torch.load(fp, map_location="cpu")
            self.frames = {int(k): v for k, v in f["frames"].items()}
            self.D = None if f["D"] is None else f["D"].to(self.b.dev)
        self.say(f"[mind] woke up with {len(self.threads)} threads, {len(self.thoughts)} recent thoughts, "
                 f"{len(self.chat)} chat lines")
