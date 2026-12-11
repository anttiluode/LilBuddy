"""LilBuddy: a small AI on your own computer that keeps thinking between messages, and that you can watch think.

    python lilbuddy.py                 # Qwen3-1.7B on the GPU; opens http://127.0.0.1:7860
    python lilbuddy.py --steps 6       # no web page: print 6 thoughts in the terminal, then stop
    python lilbuddy.py --fresh         # forget its past life (moves state/ to state_old_<time>/)
    python lilbuddy.py --smoke         # tiny random model on CPU (plumbing only)
    python lilbuddy.py --pack pack/Qwen3-1.7B.pack.pt   # run from a pack (export_pack.py): no lens or caches needed
    python lilbuddy.py --pack ... --public --host 0.0.0.0   # a shared LilBuddy (Hugging Face Space; see space/)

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
    ap.add_argument("--dtype", default="auto", help="auto = bfloat16 on GPU, float32 on CPU")
    ap.add_argument("--state", default=os.environ.get("LILBUDDY_STATE") or os.path.join(HERE, "state"))
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--pack", default="", help="a LilBuddy pack (export_pack.py) instead of the sibling repos' caches")
    ap.add_argument("--public", action="store_true",
                    help="shared mode: visitors can talk to it but not change its controls; messages rate-limited")
    ap.add_argument("--light", action="store_true", help="shorter thoughts and context (automatic on CPU)")
    ap.add_argument("--steps", type=int, default=0, help="terminal mode: this many thoughts, then stop")
    ap.add_argument("--no_browser", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--user", default="", help="name of the person talking to it (default: it does not know)")
    a = ap.parse_args()
    if a.dtype == "auto":
        a.dtype = "bfloat16" if a.device.startswith("cuda") else "float32"
    if a.smoke:
        a.device, a.dtype = "cpu", "float32"
        a.state = os.path.join(HERE, "state_smoke")
    os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
    if a.fresh and os.path.isdir(a.state):
        os.replace(a.state, a.state + time.strftime("_old_%Y%m%d_%H%M%S"))

    from buddy.brain import load, load_from_pack, ss_path
    ss_path(a.ssai)
    from buddy.mind import Mind, Config
    brain = load_from_pack(a.pack, device=a.device, dtype=a.dtype) if a.pack else load(a)
    cfg = Config()
    cfg.user = a.user
    if (a.light or a.device == "cpu") and not a.smoke:     # a CPU writes a few tokens a second: keep thoughts short
        cfg.chunk, cfg.imagine, cfg.notebook_tokens, cfg.reply_tokens, cfg.act_tokens = 32, 16, 400, 160, 70
        print("light mode: shorter thoughts and context")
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
    srv = serve(mind, host=a.host, port=a.port, public=a.public)
    url = f"http://127.0.0.1:{a.port}"
    mind.start()
    print(f"LilBuddy is awake: {url}   (Ctrl+C to put it to sleep; it remembers its life in {a.state})")
    if not a.no_browser and not a.public:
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
