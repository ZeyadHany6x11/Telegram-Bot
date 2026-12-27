# Telegram AI Agent — Render Web Service

This version uses Telegram **webhooks** (not `getUpdates` polling) and Flask, so it can run as a Render Web Service.

## Render settings

- Service type: **Web Service**
- Runtime: **Python 3**
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn main:app --workers 1 --threads 4 --timeout 120`
- Instance: **Free** (if available in your Render account/region)

Render supplies `RENDER_EXTERNAL_URL` and `PORT` automatically. On startup, the app registers `https://YOUR-SERVICE.onrender.com/telegram/webhook` with Telegram.

## Environment variables

Add these in Render → Environment:

- `APINEX_API`: your APInex API key
- `TELEGRAM_BOT_TOKEN`: your Telegram bot token
- `TELEGRAM_CHAT_ID`: your owner chat ID
- `TELEGRAM_WEBHOOK_SECRET`: optional, but recommended; use  letters/numbers/underscore/hyphen only (1–256 chars)

Do not upload `.env` or real credentials to GitHub. `.env.example` contains placeholders only.

## Notes

- Free Render web services can spin down after inactivity. The first request after sleeping can take time.
- Conversation history is stored in RAM and is lost when the service restarts or redeploys.
- This bot's Gmail SMTP tool is not included in this version. Render free services restrict outbound SMTP ports; use Gmail API or an HTTPS email provider if email sending is needed.
- The bot handles text messages and the `/start` and `/reset` commands.
- The owner-only `send_telegram` tool uses `TELEGRAM_CHAT_ID`.
