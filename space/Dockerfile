# LilBuddy on a Hugging Face Space (Docker SDK).
# The Space repo holds only this Dockerfile, README.md and the pack file (Qwen3-1.7B.pack.pt, from export_pack.py).
# The code comes from GitHub at build time, so "Factory rebuild" in the Space settings picks up the latest LilBuddy.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# the default torch wheel runs on CPU and on GPU hardware alike
RUN pip install --no-cache-dir --user torch "transformers>=4.51"

RUN git clone --depth 1 https://github.com/anttiluode/LilBuddy.git && \
    git clone --depth 1 https://github.com/anttiluode/SelfSteeringAI.git

COPY --chown=user Qwen3-1.7B.pack.pt /home/user/app/

EXPOSE 7860
# its life is kept in /data if the Space has persistent storage, otherwise it starts fresh on every restart
CMD ["sh", "-c", "if [ -d /data ] && [ -w /data ]; then export LILBUDDY_STATE=/data/lilbuddy/state; export HF_HOME=/data/hf; fi; cd LilBuddy && exec python lilbuddy.py --pack ../Qwen3-1.7B.pack.pt --public --host 0.0.0.0 --port 7860 --no_browser"]
