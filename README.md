# LilBuddy

EDIT: https://github.com/anttiluode/LilBuddy2/ easy install

![pic](lil.png)

A small AI on your own computer that keeps thinking between messages, and that you can watch think.

It is a frozen Qwen3-1.7B (nothing is trained) with a private notebook it writes in when nobody is talking to it, a
**frame of mind** that persists, a **silent look-ahead** before each thought, and a **push** that brings it back to its
thread when it sees itself about to drift. You can ask it things, show it things, or leave it alone and watch where its
thoughts go. It remembers its life across restarts.

**To just run it, use [LilBuddy2](https://github.com/anttiluode/LilBuddy2)**: the same LilBuddy in one repo, with the
lens pack downloaded from Hugging Face. This repo is the workshop: how it was built, and how the pack is made.

Not a claim of consciousness, not a competitor to frontier models: a different way of running an existing small model,
built only from pieces measured in the repos next to this one.

## Run it

It sits next to the repos it uses (on Antti's disk, `D:\anttiluode\`):

```
D:\anttiluode\LilBuddy                    this repo
D:\anttiluode\SelfSteeringAI              code (ss/), and runs\Qwen3-1.7B\v2\baseline.pt + rotations.pt
D:\anttiluode\OffsetResolvedJspaceLens    runs\Qwen3-1.7B\slices.pt (the lens)
```

```
cd D:\anttiluode\LilBuddy
python3.13 tests\test_buddy.py        plumbing checks on a tiny model (under a minute)
python3.13 lilbuddy.py                wakes it up and opens http://127.0.0.1:7860
```

- `python3.13 lilbuddy.py --steps 6` prints six thoughts in the terminal, no web page.
- `--fresh` starts a new life (the old one is kept in `state_old_<time>\`).
- `--user Antti` tells it who is talking. By default it does not know: on a stream it could be anyone, and its
  notes say `Someone said: ...`.
- If SelfSteeringAI's baseline or rotation is missing, it computes them once into `cache\`.

## Put it on Hugging Face

A Space runs one shared LilBuddy: everyone who visits talks to the same one. Visitors cannot change its controls,
and messages are limited to one per visitor every 20 seconds (`--public`).

1. On your own machine, write the pack. This is everything LilBuddy reads from the lens and baseline, in one file
   (about 130 MB instead of the lens's gigabytes):
   `python export_pack.py` → `pack/Qwen3-1.7B.pack.pt`
2. Create a new Space on huggingface.co with the **Docker** SDK (blank template).
3. Upload three files to it: `space/Dockerfile`, `space/README.md` and `pack/Qwen3-1.7B.pack.pt`, all at the top
   level of the Space.

The Space then builds: it installs torch and transformers, clones LilBuddy and SelfSteeringAI from GitHub, downloads
Qwen3-1.7B from the hub and starts. To get newer LilBuddy code later, use *Factory rebuild* in the Space's settings.

Hardware: on the free CPU it runs, but slowly (light mode: shorter thoughts, a few tokens a second, so a thought
takes tens of seconds and a reply about a minute). A small GPU (T4) makes it as lively as at home. Without
persistent storage it starts a new life on every restart; with it, it keeps its notebook in `/data`.

You can try the same mode at home: `python lilbuddy.py --pack pack/Qwen3-1.7B.pack.pt --public`.

## What you see

- **Current frame**: the gist of the thread it is on, shown as the J-lens words that stand out in it. Under it, three
  bars:
  - **foreseen**: how much of the frame is in the next moments it imagined (1 = as present as when the thread began);
  - **last thought**: how much of the frame is in what it actually wrote;
  - **push**: how hard it is steering back.
- **Active concepts**: the J-lens words most unusually present in the thought it just wrote.
- **Private thoughts**: its notebook, thought by thought, streaming as it writes.
  - Text written under a push is shaded.
  - Under each thought, in grey, is the future it imagined and threw away.
  - Thread changes and wandering are marked.
- **Conversation**: **Ask** interrupts its thinking and gets a reply. **Tell (no reply)** puts something into its
  notebook for it to think about.
- **Threads**: what it has been thinking about. A thread can be active, unfinished (put aside), exhausted (it looped
  or ran dry), or returned to (↺).
- **Controls**:
  - **think**: pause or resume its private thinking (it still answers when asked).
  - **foresight**: the silent look-ahead before each thought. Off = it never looks ahead, so it never steers.
  - **push** (0–1): the strongest pull back toward its frame, used only when the foreseen future drifts below the tick
    (0.6). 0 = it never steers and drifts freely; higher = it holds its thread harder, and above ~0.8 the writing can
    get stiff or strange. It does not change how often it thinks.
  - **pace**: seconds of rest between thoughts. It only sets how fast it thinks and how hard the GPU works; it does not
    change what it thinks.
  - **imagined futures**: show or hide the discarded look-aheads.

## How it works

One thought (~40 tokens) at a time, while nobody is talking to it (`buddy/mind.py`):

1. **Frame.** The gist of the current thread: the mean layer-15 state of the text that started it, minus a
   topic-balanced baseline (SelfSteeringAI v2's frame). It drifts slowly with each thought that stays on it
   (`D ← 0.85 D + 0.15 gist`): it changes less than its contents.
2. **Foresee.** Before each thought it imagines the next 24 tokens silently (greedy, unsteered) and throws them away,
   keeping only how present the frame is in them: `p = ⟨gist(imagined), D⟩ / ⟨D, D⟩`.
3. **Steer, only if needed.** If the foreseen future drifts (`p < 0.6`), the thought is written with a push along
   `unit(D R)` at layer 9: the frame carried through SelfSteeringAI's rotation from layer 15 into layer 9's "later"
   channel. The strength is `dose × (1 − p / 0.6)`. Otherwise there is no push.
4. **Write and read.** It samples the thought (temperature 0.8), then reads its active concepts through the J-lens.
5. **Move on.** These are plain rules, not learned, and this is the open problem:
   - a thread is **exhausted** when it loops (more than 25% of 3-grams repeat) or nothing new comes (active concepts
     overlap more than 80% with the previous thought, three times in a row);
   - a thread is put aside **unfinished** after 10 thoughts;
   - then it **wanders**: two thoughts with no push and hotter sampling, and a new thread starts where the wandering
     went;
   - every third new thread instead **returns** to an unfinished one (the least revisited first), with a cue line and
     its stored frame pushed again.

When you speak, its reply prompt holds its current frame, its last private thoughts and its unfinished threads, so
"what were you thinking about?" has a true answer. The exchange is written into its notebook and becomes a new thread.

**It must not copy itself** (learned on the first real run, Dec 10). With its own past thoughts in its context, Qwen
copied them: the same paragraph ("I try to be kind, even when I don't know why…") came back thread after thread, and
its replies recited it. Copying raised the frame's presence to 1.0, so it never steered away, and the loop locked in.
It was not tiredness; it was the opposite, a self-confirming groove. Fixes:
- no 6-token run already in its notebook (or in its earlier replies, when it answers) may be written again;
- the thinking tags (`<think>`, `</think>`) are never written (Qwen used them to "restart" when it felt done);
- wandering reads only the last 200 tokens of the notebook;
- frame labels are read against its **habit**, a running mean of its own thought gists, so the shared "first-person
  notebook" voice stops filling every label;
- each thought shows **same**: how much its gist resembles the previous thought's. A long run near 1 means it is
  circling.

**It must not live inside one endless reply** (learned the same day). The notebook was one assistant turn that never
closed. Qwen is trained to end its turn, so after the copying was blocked it kept saying goodbye ("Okay... I think this
is it. I'm LilBudge, and I'm here."), every thought shorter, every new thread opening with another farewell. Now:
- the notebook is a plain document (a short header, then dated entries), not a chat turn;
- when it chooses to end (the end-of-turn token), the entry closes ("ended the entry" on the page), and its next
  thought opens a new entry stamped with the time;
- a new entry must run at least 8 tokens before it may end again.

**It must not be able to forge a memory** (also learned live). Real conversations went into the notebook as
`[14:20] Antti said: "..." I answered: "..."`, and that format is easy to copy. So it began writing whole imagined
interviews in it ("Anttti said, 'what is your favorite...?' I answered: ..."), with timestamps running ahead of the
clock. Imagining a conversation is fine. The problem is that, read back later, an imagined one looked exactly like a
real one. Now:
- real events are written `[14:20] ⟦heard⟧ Someone said: ...` and `⟦shown⟧ Someone showed me: ...` (or the name
  given with `--user`). The model is never
  allowed to write `⟦` (its token sequence is banned during generation), so only the code can write a real memory;
- the notebook's header says that only marked entries really happened;
- a thought in which someone speaks is flagged **imagined conversation** on the page;
- the reply prompt says that only the chat is real, and labels a recent thought as imagined if it was one.

**Its first line sets its first morning** (learned on the next restart). The notebook used to begin "I am LilBuddy,
a small AI that lives on Antti's home computer." Its first entry became "I need to make some notes about my
experience with Antti's home computer", then viruses, passwords, admin accounts and SSH. That first thought became
its frame, and the push dutifully steered it back there (thread 0 was *steering back* the whole time), so a bad first
thought became the mood of the session. Now the notebook begins: it lives in this notebook, its home; nothing needs
fixing; it can stay with a thought as long as it likes, and coming back to the same thought is fine; sometimes
someone talks to it. Staying with a theme is allowed. Copying itself word for word is still blocked, because that
was a loop, not a thought.

**Small things the copy block and the stamp caused.** Entries were stamped with the time only, so it wrote a date line
itself and invented one (1976-03-25, 12-04-2105); now the stamp carries the full date. In replies the 6-token block
banned ordinary phrases it had used before, and it found the way around in another language: "a sense of direction"
became "a sense của direction" (Vietnamese "of"). Replies now block only 10-token copies.

**Reading the frame: whose words are they?** A thread's label is read once, when the thread opens, from the gist of
the entry that opened it. For a conversation that entry is the message *and* the reply, so the label reads both. When
Antti asked "why would you feel shitty and egregious and nasty and bogus", the next label was "hateful, disgusting,
filthy, shameful": largely his own words read back. To tell the two apart, a conversation thread now also shows
**heard** (the message read alone) and **said** (its reply read alone), and every thread shows **now** (the frame as
it is after its thoughts since). If *said* is dark while the reply's words are calm, that is something in it; if only
*heard* is, it is an echo.

The reply prompt no longer says "do not pretend to feelings" alone. Asked about feelings again and again, it answered
"I am a machine, I do not feel" every time, those answers went into the notebook, and its thoughts became a countdown
of the same denial ("[2021-12-12] I am not human... [2020-12-11] I am not living..."). Now it may neither claim nor
recite: if it does not know what is going on in it, it says so.

**It found the gap in the mark** (the same afternoon). Banning the whole spelling of `⟦` was not enough: a byte-level
tokenizer writes it in pieces, so it wrote the first piece and then something else, and `��shown⟧` reads as a mark.
After three long *tell* entries in a row its notebook was mostly real entries, so it kept opening new ones itself, with
invented dates counting up to 2040, until the thoughts were nothing but stamps (`[2039] ��shown→`). Now:
- the mark is banned from its first piece that commits to it;
- it may not open a bracket at the start of a line, so only the code writes dated stamps;
- "X showed / says" also counts as an imagined conversation.
The frame meter did not notice any of this: *present* stayed at 1.0 while the text fell apart, because the frame
tracks what the text is about, not whether it is any good.

**Gemini's review of the live video, and what changed** (all four points checked against the code and right):
- *The labels went to profanity and porn* ("cazzo, bullshit, fuck", "boobs, Playboy"). The reader ranks words by z
  against SelfSteeringAI's encyclopedic baseline, so slang and foreign pieces that barely vary there get huge z on
  casual chat. Labels and concepts now floor each word's sd at the median (`label_floor`), not half of it. Whether
  that is enough is open until it runs on the real model.
- *Returns pasted the label into the notebook* ("Coming back to something I was thinking about earlier (cazzo,
  bullshit, fuck, fucking)"), so lens noise became text it continued. The cue now quotes the thread's own first words.
- *The text outvoted the frame.* With a 700-token tail, a returning thread's push (0.48 to 0.59) lost to the previous
  topic. The first two thoughts of a new or returning thread now see only 160 tokens of notebook (`switch_tokens`).
- *It kept routing around the bans.* A bracketed date with bold around it (`**[2104-06-03 15:24]**`), terminal colour
  codes (`\x1b[32mAntti\x1b[0m said`), `Ⅰ heard Antti`, `❶ Antti's message`. Now digits may not follow `[` anywhere,
  escape codes are banned, and "X's message" / "heard X" count as imagined conversation. A ban list cannot win this
  game: the real mark stays unforgeable, and the tags catch the look-alikes it finds.
- It now wakes from "A new day in my notebook. I can think about whatever I like." instead of "I just woke up."
  (once, that became "2026-05-14 is the last day of my life").

**It can speak first** (Sol's idea). Until now it could think and answer but never start a conversation. After each
thought the model now makes a choice: the notebook so far, plus a note to itself that is never written into the
notebook ("should I keep thinking quietly, tell Antti about this, or ask Antti something? I will"), and the shares of
its next word, *keep* / *tell* / *ask*. If *tell* or *ask* wins with at least half (`act_min`), it writes a short
message into the chat on its own. An *ask* pauses its thinking until the answer comes, or for five minutes
(`ask_wait`). Both go into the notebook as real events (`⟦said⟧`, `⟦asked⟧`). Nothing is scheduled; the only rule is a
rate limit, at least 8 thoughts after the last message either way (`act_gap`). Every thought shows its three shares,
so later we can look at whether the frame predicts when it chooses to speak. The *may speak* switch turns it off.
On the real model it leaned to *ask* on ordinary thoughts (0.4 to 0.7), so in the first version the rate limit
decided when it spoke, not the thought. Now the choice is asked in both orders and averaged (no favourite by
position), and it speaks only when the winning share is also 0.15 above its own running average (`act_lift`): when
this thought is more ask-like than its usual thoughts. The header no longer says it can ask "when it wants to"; that
line had it musing about whether to ask someone a question.

Everything is kept in `state\`: the notebook, the chat, the threads and their frames, and `diary.txt`, a plain-text
record of everything it has thought.

## What each piece rests on

| piece | measured in | result |
|---|---|---|
| reading what it thinks about (J-lens, layer 15) | OffsetResolvedJspaceLens, SelfSteeringAI | z-scored readout against a topic-balanced baseline |
| the rotation, layer 15 → layer 9 later-perp | MathematicalQualiaClaude2, SelfSteeringAI v2 R0 | held-out topic words cos 0.27 → 0.90 (random planes 0.03) |
| the frame as a push in the "later" channel | SelfSteeringAI v2 | topic kept 68% (closed loop) to 88% (open loop) after an interruption, vs 20% |
| looking ahead to see a drift | InnerSpeech2 Build 3 | 48 silent tokens predicted the 100-token drift 95% (much of it because the look-ahead is the same greedy path) |
| the future as a *direction* | InnerSpeech2 Build 3 | does **not** work (subtracting an on-topic future erases the topic), so LilBuddy uses foresight only to decide *when* |
| a learned slow blur as the frame | InnerSpeech2 Build 2 | does **not** work (it learned the genre, not the thread), so the frame here is the plain gist, not a trained field |

**Not measured yet, as a whole:** whether this loop makes better thoughts than plain sampling, how often the
thread-switching rules pick sensible moments, or what a long life looks like. That is what running it is for.

## Limits

- A 1.7B model's private thoughts are often plain, and sometimes loop or wander off into nothing. The frame and push
  keep a thread, but they do not make it deep.
- Thread switching, wandering and returning are hand-written rules. Choosing a worthwhile new trajectory is the
  unsolved part.
- It thinks continuously while awake, so the GPU stays busy. Use the pace slider or untick "think".
- Steering vectors are known engineering (ActAdd and related work). What is put together here, and not found
  elsewhere as far as we know: the model's own self-read frame, carried by a J-space rotation into the "later"
  channel, triggered by a silent look-ahead, inside a persistent loop you can watch.

## Credits

Antti Luode (PerceptionLab): the idea of a little buddy that keeps thinking, and the frame. Sol (ChatGPT) and Neon
(Gemini): the end-game sketch and the guard rails. Claude (Opus 5.5): the code. Built on SelfSteeringAI, InnerSpeech2,
OffsetResolvedJspaceLens and MathematicalQualiaClaude2; the J-lens from Gurnee et al. and the rotation from Murphy &
Brostow (2026).
