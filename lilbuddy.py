"""LilBuddy: a small AI on your own computer that keeps thinking between messages, and that you can watch think.

    python lilbuddy.py                 # Qwen3-1.7B on the GPU; opens http://127.0.0.1:7860
    python lilbuddy.py --steps 6       # no web page: print 6 thoughts in the terminal, then stop
    python lilbuddy.py --fresh         # forget its past life (moves state/ to state_old_<time>/)
    python lilbuddy.py --smoke         # tiny random model on CPU (plumbing only)

Needs, next to this folder: SelfSteeringAI (code + its v2 baseline and rotation) and OffsetResolvedJspaceLens (the
lens). See README.md.
"""
import argparse
import os
import sys
import threading
import time
import webbrowser

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--ssai", default=os.path.join(HERE, "..", "SelfSteeringAI"))
    ap.add_argument("--orl", default=os.path.join(HERE, "..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--state", default=os.path.join(HERE, "state"))
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--steps", type=int, default=0, help="terminal mode: this many thoughts, then stop")
    ap.add_argument("--no_browser", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--user", default="", help="name of the person talking to it (default: it does not know)")
    a = ap.parse_args()
    if a.smoke:
        a.device, a.dtype = "cpu", "float32"
        a.state = os.path.join(HERE, "state_smoke")
    if a.fresh and os.path.isdir(a.state):
        os.replace(a.state, a.state + time.strftime("_old_%Y%m%d_%H%M%S"))

    from buddy.brain import load, ss_path
    ss_path(a.ssai)
    from buddy.mind import Mind, Config
    brain = load(a)
    cfg = Config()
    cfg.user = a.user
    if a.smoke:
        cfg.chunk, cfg.imagine, cfg.max_chunks, cfg.pace, cfg.reply_tokens = 10, 6, 3, 0.0, 12
    mind = Mind(brain, cfg, a.state)

    if a.steps:
        for _ in range(a.steps):
            mind.step()
            th = mind.thoughts[-1]
            print(f"\n[thread {th['thread']} | {th['kind']} | foreseen {th['presence_foreseen']} | push {th['gain']} "
                  f"| concepts {', '.join(th['concepts'][:5])}]")
            print("".join(t for t, _ in th["tokens"]))
        return

    from buddy.server import serve
    srv = serve(mind, port=a.port)
    url = f"http://127.0.0.1:{a.port}"
    mind.start()
    print(f"LilBuddy is awake: {url}   (Ctrl+C to put it to sleep; it remembers its life in {a.state})")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        mind.stop()
        mind.save()
        srv.server_close()
        print("\nLilBuddy is asleep.")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
