---
title: Srm Online Bot
emoji: 🐢
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# SRM Online Subtitle Bot (24/7 Free Cloud Edition)

Unified 24/7 online version of:
- **`SRM_AUTOSUB_BOT`** — English speech transcription + styled `.ass` subtitles
- **`SRM_TAMIL_SUB`** — Smart embedded subtitle extraction, transcription, and Tamil `.srt` translation

## Why This Runs 24/7 for Free

The original Colab/Kaggle bots load `distil-large-v3` and `NLLB-200` locally (2–4 GB RAM/GPU), which cannot run on 512 MB free cloud tiers.

This online edition solves that with:
1. **Cloud Whisper ASR (Groq Free Tier)** — Uses `whisper-large-v3-turbo` via Groq's free API with word-level timestamps (~100x real-time, <100 MB RAM). Long audio is compressed to 16kHz mono MP3 and auto-chunked if >24 MB.
2. **Free Tamil Translation** — Uses free Google Translate (`deep-translator`, no API key required) or optional Groq LLM (`llama-3.3-70b-versatile`) with automatic fallback.
3. **Smart Embedded Subtitle Fast-Track** — Extracts existing English `.srt` tracks directly via `ffprobe`/`ffmpeg` before calling any ASR API.
4. **Built-in `/health` Web Server** — Runs `aiohttp` on `$PORT` alongside Pyrogram so free hosts (Render, Koyeb, Hugging Face Spaces) keep the service alive 24/7 when pinged by UptimeRobot / cron-job.org.

## Bot Commands

| Command | Description |
| :--- | :--- |
| `/start` | Main menu & active mode |
| `/mode` | Toggle between **Tamil (`.srt`)** and **English Styled (`.ass`)** |
| `/speed` | View active cloud engine & translation backend |
| `/settings` | View subtitle formatting & timing rules |
| `/help` | Usage instructions |
| `/about` | Bot & original developer credits |

## Free 24/7 Deployment

### Option 1: Render (Free Web Service) + UptimeRobot
1. Push `SRM_ONLINE_BOT/` to a GitHub repository.
2. On [Render](https://render.com), create a **New Blueprint** (uses `render.yaml`) or **New Web Service** with Docker runtime (`Free` plan).
3. Set environment variables:
   - `API_ID`, `API_HASH` (from https://my.telegram.org)
   - `BOT_TOKEN` (from `@BotFather`)
   - `GROQ_API_KEY` (free at https://console.groq.com/keys)
4. Copy your Render URL (e.g. `https://your-bot.onrender.com/health`) and add a free 5-minute HTTP monitor on [UptimeRobot](https://uptimerobot.com) or [cron-job.org](https://cron-job.org) to keep it awake 24/7.

### Option 2: Koyeb (Free Tier)
1. Deploy from GitHub using the included `Dockerfile`.
2. Add the same environment variables (`API_ID`, `API_HASH`, `BOT_TOKEN`, `GROQ_API_KEY`).

### Option 3: Hugging Face Spaces (Free Docker Space, 16 GB RAM)
1. Create a new **Docker** Space and upload `SRM_ONLINE_BOT/`.
2. Set `PORT=7860` and your Telegram + Groq secrets in Space Settings.
