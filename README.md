# Telegram AI Agent (Render Background Worker)

## Files
- `main.py`: Telegram polling bot and LangChain agent.
- `requirements.txt`: Python dependencies.
- `.env.example`: environment variable names only; do not put real secrets here.
- `.gitignore`: prevents secrets and local Python files from being committed.

## Run locally
1. Create a `.env` file based on `.env.example`.
2. Fill in your real API keys and Telegram values.
3. Install dependencies: `pip install -r requirements.txt`
4. Start: `python main.py`

## Render settings
Create a **Background Worker** connected to this GitHub repository.
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `python main.py`

Add these Environment Variables in Render (do not upload `.env`):
- `APINEX_API`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

The bot uses Telegram long polling (`getUpdates`), so use a Background Worker, not a Web Service. Render Background Workers are paid services.

## Important
- Do not commit `.env` or share bot tokens/API keys.
- Run only one instance of this bot with the same Telegram token; multiple polling instances can conflict.
- If a token or password has been exposed, revoke it and create a replacement before deploying.
