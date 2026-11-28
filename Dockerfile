FROM python:3.12-slim AS builder

WORKDIR /build
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends build-essential git && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml setup.py README.md ./
COPY src ./src

RUN python -m venv /opt/cesso/.venv && \
    /opt/cesso/.venv/bin/pip install --no-cache-dir --upgrade pip setuptools cython && \
    /opt/cesso/.venv/bin/pip install --no-cache-dir --no-build-isolation .

# Clone official lichess-bot pinned to a verified commit
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LICHESS_BOT_DOCKER=true

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/cesso/.venv /opt/cesso/.venv
COPY config /opt/cesso/config
COPY openings /opt/cesso/openings
COPY src /opt/cesso/src

WORKDIR /lichess-bot
RUN git init -q . && \
    git remote add origin https://github.com/lichess-bot-devs/lichess-bot.git && \
    git fetch --depth 1 origin 960bcad4ec5069547cc5fcfd496c47a70280ff56 && \
    git checkout -q FETCH_HEAD && \
    pip install --no-cache-dir -r requirements.txt

# Install the official extension hooks after checkout; do not patch upstream code.
COPY src/cesso/lichess/extra_game_handlers.py /lichess-bot/extra_game_handlers.py

CMD ["sh", "-c", "PYTHONPATH=/opt/cesso/src python3 -m cesso.lichess.config --output /lichess-bot/config.yml && exec python3 /lichess-bot/lichess-bot.py --disable_auto_logging"]
