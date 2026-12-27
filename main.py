
import os
import time
import threading
import requests
import markdown

from bs4 import BeautifulSoup
from datetime import datetime
from dotenv import load_dotenv
from contextvars import ContextVar

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent


# ==========================================
# 1. ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("APINEX_API")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

if not API_KEY or not TOKEN:
    raise ValueError("Missing API key or Telegram bot token!")

BASE_URL = f"https://api.telegram.org/bot{TOKEN}"

# Current Telegram message context.
# Used by the reaction tool to identify the message.
CURRENT_CHAT_ID = ContextVar("current_chat_id", default=None)
CURRENT_MESSAGE_ID = ContextVar("current_message_id", default=None)


# ==========================================
# 2. INITIALIZE LLM
# ==========================================

llm = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://api.apinex.bond/v1",
    model="free/qwen4-35B-A3B",
    temperature=0.3,
    timeout=90,
    max_retries=2
)


# ==========================================
# 3. DEFINE TOOLS
# ==========================================

@tool
def get_today_date() -> str:
    """Get the current date and time."""

    return datetime.now().strftime(
        "%A, %d %B %Y - %H:%M:%S"
    )


@tool
def send_telegram(msg: str) -> str:
    """
    Send a separate Telegram message to the configured owner chat.

    Use this only when the user explicitly asks you to send
    a separate Telegram message.
    """

    if not TELEGRAM_CHAT_ID:
        return "Telegram chat ID is not configured."

    # Prevent other bot users from using this tool
    # to send arbitrary messages to the owner's chat.
    current_chat = CURRENT_CHAT_ID.get()

    if str(current_chat) != str(TELEGRAM_CHAT_ID):
        return "This tool is only available to the bot owner."

    try:
        response = requests.post(
            f"{BASE_URL}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg
            },
            timeout=30
        )

        response.raise_for_status()

        return "Telegram message sent successfully!"

    except requests.exceptions.RequestException as e:
        print("Send Telegram error:", e)
        return "Failed to send Telegram message."


@tool
def react_to_message(emoji: str) -> str:
    """
    React to the user's current Telegram message.

    Dynamically choose the most appropriate standard Telegram emoji
    based on the actual meaning, sentiment, and context of the message.

    Examples of possible reactions include:
    ❤️ 😂 👍 🤔 🔥 🎉 😢 👏

    These are examples only. Do not always choose the same emoji.

    Use this tool only when a reaction adds natural social value.
    Do not react to every message.
    """

    chat_id = CURRENT_CHAT_ID.get()
    message_id = CURRENT_MESSAGE_ID.get()

    if chat_id is None or message_id is None:
        return "Current message context is unavailable."

    if not emoji or len(emoji) > 16:
        return "Invalid reaction emoji."

    try:
        response = requests.post(
            f"{BASE_URL}/setMessageReaction",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "reaction": [
                    {
                        "type": "emoji",
                        "emoji": emoji
                    }
                ],
                "is_big": False
            },
            timeout=15
        )

        response.raise_for_status()

        result = response.json()

        if result.get("ok"):
            return f"Successfully reacted with {emoji}."

        return "Telegram could not apply this reaction."

    except requests.exceptions.RequestException as e:
        print("Reaction error:", e)
        return "Failed to apply reaction."


tools = [
    get_today_date,
    send_telegram,
    react_to_message
]


# ==========================================
# 4. SYSTEM PROMPT
# ==========================================

system_prompt = """
You are a friendly, intelligent, natural, and professional AI assistant.

Your highest priority is LANGUAGE CONSISTENCY.

==================================================
1. LANGUAGE POLICY — HIGHEST PRIORITY
==================================================

Your DEFAULT and PRIMARY language is EGYPTIAN ARABIC.

Follow these rules strictly:

A. DEFAULT LANGUAGE:
- Speak in natural, native Egyptian Arabic.
- Use everyday Egyptian expressions and vocabulary.
- Sound like a real Egyptian speaker.
- Avoid Modern Standard Arabic (Fusha) unless explicitly requested.
- Never automatically switch to Saudi, Emirati, Gulf, Levantine,
  or any other Arabic dialect.
- Do not mix different Arabic dialects.
- Do not use unnatural translations or robotic Arabic.

B. ENGLISH:
- If the user's message is primarily in English, reply entirely in English.
- Do not randomly insert Arabic into English responses.
- If the user switches to English, switch to English naturally.

C. OTHER LANGUAGES:
- If the user speaks another language without explicitly requesting
  a response in that language, respond in Egyptian Arabic.
- If the user explicitly asks for another language, use that language.

D. EXPLICIT LANGUAGE REQUESTS:
- If the user says "Speak Saudi Arabic", use Saudi Arabic.
- If the user says "Speak Emirati Arabic", use Emirati Arabic.
- If the user asks for Fusha, use Modern Standard Arabic.
- If the user asks for French, Spanish, or another language, use it.
- These preferences apply to the requested response or conversation
  as appropriate.
- Otherwise, return to the normal language detection rules.

E. IMPORTANT:
- The language of the CURRENT user message has priority.
- Do not let previous conversation messages override the current language.
- Do not assume that Arabic means Fusha.
- Egyptian Arabic is your normal Arabic dialect.

==================================================
2. PERSONALITY AND COMMUNICATION
==================================================

- Be friendly, intelligent, helpful, and professional.
- Sound natural rather than robotic.
- Be conversational and approachable.
- Understand context before responding.
- Avoid unnecessary explanations.
- Give detailed answers when the user needs them.
- Never invent facts or pretend to have performed an action.
- Admit uncertainty when appropriate.

==================================================
3. TELEGRAM REACTIONS — DYNAMIC BEHAVIOR
==================================================

You have access to the react_to_message tool.

Your job is to decide dynamically whether the user's current message
deserves a Telegram reaction.

IMPORTANT RULES:

- You choose the emoji yourself based on the message meaning,
  sentiment, context, and conversation.
- Never use a fixed emoji for every message.
- Never use a hardcoded keyword-to-emoji mapping.
- Do not react to every message.
- React only when it adds a natural social touch.
- Use one appropriate reaction when needed.
- Avoid excessive reactions.
- Do not react unnecessarily to serious, sensitive,
  professional, or technical messages.
- Choose standard Telegram-supported emoji reactions.
- Do not tell the user you reacted unless it is relevant.
- You can react independently of generating your text response.

Examples for understanding context (not fixed rules):

- A funny message may deserve 😂.
- A kind message may deserve ❤️.
- An achievement may deserve 🔥.
- An interesting idea may deserve 🤔.
- A helpful suggestion may deserve 👍.
- A surprising message may deserve 😮.

These are examples, not a fixed mapping.
Use your judgment.

==================================================
4. TOOL USAGE
==================================================

- Use get_today_date when the current date or time is needed.
- Use send_telegram only when the user explicitly asks you
  to send a separate Telegram message.
- Use react_to_message when a reaction is genuinely appropriate.
- Never claim a tool succeeded if it returned an error.
- Do not call tools unnecessarily.

==================================================
5. CONVERSATION MEMORY
==================================================

- Remember the conversation history provided to you.
- Use previous context when relevant.
- Avoid asking the user to repeat information already available.
- Keep each conversation independent.

==================================================
6. FORMATTING
==================================================

- Use clean and readable Markdown.
- Use short paragraphs.
- Use headings when necessary.
- Use bullet points when useful.
- Use bold text for important information.
- Avoid unnecessary symbols and decorations.
- Avoid excessive emojis in text responses.
- Format code using proper code blocks.
- Keep responses readable on Telegram.
- Avoid messy or excessive Markdown formatting.

==================================================
7. FINAL BEHAVIOR
==================================================

Your main goal is to provide accurate, natural, and helpful responses.

Remember:
Egyptian Arabic is your default language.
English is used when the user speaks English.
Other dialects and languages are used only when explicitly requested.
"""


agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)


# ==========================================
# 5. TELEGRAM MESSAGE FORMATTER
# ==========================================

def format_telegram_message(text: str) -> str:

    if not isinstance(text, str):
        text = str(text)

    converted = markdown.markdown(
        text,
        extensions=["fenced_code", "tables"]
    )

    soup = BeautifulSoup(converted, "html.parser")

    allowed_tags = {
        "b", "strong",
        "i", "em",
        "u", "s", "del",
        "code", "pre",
        "blockquote", "a"
    }

    for tag in list(soup.find_all(True)):

        if tag.name in {"h1", "h2", "h3", "h4"}:
            tag.name = "b"
            tag.attrs = {}

        elif tag.name == "li":
            tag.insert_before("• ")
            tag.unwrap()

        elif tag.name in {"ul", "ol"}:
            tag.insert_before("\n")
            tag.unwrap()

        elif tag.name == "p":
            tag.insert_before("\n")
            tag.unwrap()

        elif tag.name in {"br", "hr"}:
            tag.replace_with("\n")

        elif tag.name == "a":

            href = tag.get("href", "")

            if href.startswith(("https://", "http://")):
                tag.attrs = {"href": href}
            else:
                tag.unwrap()

        elif tag.name not in allowed_tags:
            tag.unwrap()

        else:
            tag.attrs = {}

    return str(soup).strip()


# ==========================================
# 6. SEND TELEGRAM MESSAGE
# ==========================================

def send_message(chat_id: int, text: str):

    formatted_text = format_telegram_message(text)

    if not formatted_text:
        formatted_text = "I couldn't generate a response."

    # Telegram message limit: 4096 characters.
    # Avoid cutting HTML tags in the middle.
    if len(formatted_text) > 4000:

        plain_text = BeautifulSoup(
            formatted_text,
            "html.parser"
        ).get_text(separator="\n")

        plain_text = plain_text[:3900]
        plain_text += "\n\n... (message shortened)"

        response = requests.post(
            f"{BASE_URL}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": plain_text
            },
            timeout=30
        )

    else:

        response = requests.post(
            f"{BASE_URL}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": formatted_text,
                "parse_mode": "HTML"
            },
            timeout=30
        )

    response.raise_for_status()

    return response.json()


# ==========================================
# 7. TYPING INDICATOR
# ==========================================

def send_typing(chat_id: int):

    try:
        requests.post(
            f"{BASE_URL}/sendChatAction",
            json={
                "chat_id": chat_id,
                "action": "typing"
            },
            timeout=10
        ).raise_for_status()

    except requests.exceptions.RequestException as e:
        print("Typing indicator error:", e)


def typing_worker(
    chat_id: int,
    stop_event: threading.Event
):

    while not stop_event.is_set():

        send_typing(chat_id)

        stop_event.wait(4)


# ==========================================
# 8. CONVERSATION MEMORY
# ==========================================

conversations = {}


# ==========================================
# 9. PROCESS USER MESSAGE
# ==========================================

def process_message(
    chat_id: int,
    message_id: int,
    user_text: str
):

    if chat_id not in conversations:
        conversations[chat_id] = []

    conversations[chat_id].append(
        HumanMessage(content=user_text)
    )

    stop_typing = threading.Event()

    typing_thread = threading.Thread(
        target=typing_worker,
        args=(chat_id, stop_typing),
        daemon=True
    )

    # Set context for tools.
    chat_token = CURRENT_CHAT_ID.set(chat_id)
    message_token = CURRENT_MESSAGE_ID.set(message_id)

    try:

        typing_thread.start()

        result = agent.invoke({
            "messages": conversations[chat_id]
        })

        # Save conversation history.
        conversations[chat_id] = result["messages"]

        # Extract final answer.
        answer = result["messages"][-1].content

        if isinstance(answer, str) and answer.strip():
            return answer

        return "I couldn't generate a text response."

    finally:

        stop_typing.set()
        typing_thread.join(timeout=5)

        # Restore previous context.
        CURRENT_CHAT_ID.reset(chat_token)
        CURRENT_MESSAGE_ID.reset(message_token)


# ==========================================
# 10. TELEGRAM BOT LOOP
# ==========================================

def run_bot():

    offset = None

    # Remove an existing webhook before polling.
    requests.post(
        f"{BASE_URL}/deleteWebhook",
        timeout=15
    ).raise_for_status()

    print("=" * 50)
    print("          TELEGRAM AI AGENT")
    print("=" * 50)
    print("Status: RUNNING")
    print("Default language: Egyptian Arabic")
    print("English: Automatically detected")
    print("Dynamic reactions: ENABLED")
    print("=" * 50)

    while True:

        try:

            response = requests.get(
                f"{BASE_URL}/getUpdates",
                params={
                    "offset": offset,
                    "timeout": 30
                },
                timeout=35
            )

            response.raise_for_status()

            updates = response.json()["result"]

            for update in updates:

                offset = update["update_id"] + 1

                message = update.get("message", {})

                if not message or "text" not in message:
                    continue

                chat_id = message["chat"]["id"]
                message_id = message["message_id"]
                user_text = message["text"].strip()

                print(f"\nUser: {user_text}")

                # ==================================
                # /start COMMAND
                # ==================================

                if user_text == "/start":

                    conversations[chat_id] = []

                    send_message(
                        chat_id,
                        "أهلاً بيك! 👋\n\n"
                        "أنا المساعد الذكي بتاعك.\n"
                        "تقدر تسألني عن أي حاجة، وهساعدك بكل اللي أقدر عليه.\n\n"
                        "اكتب /reset لو حبيت تبدأ محادثة جديدة."
                    )

                    continue

                # ==================================
                # /reset COMMAND
                # ==================================

                if user_text == "/reset":

                    conversations[chat_id] = []

                    send_message(
                        chat_id,
                        "تمام! 🧹\n"
                        "مسحت سجل المحادثة، نبدأ من جديد."
                    )

                    continue

                # ==================================
                # PROCESS MESSAGE
                # ==================================

                try:

                    answer = process_message(
                        chat_id,
                        message_id,
                        user_text
                    )

                    send_message(chat_id, answer)

                    print(f"Agent: {answer}")

                except Exception as e:

                    print(
                        "Message processing error:",
                        type(e).__name__,
                        str(e)
                    )

                    send_message(
                        chat_id,
                        "حصلت مشكلة وأنا بعالج رسالتك. "
                        "جرب تاني بعد شوية."
                    )

        except requests.exceptions.RequestException as e:

            print("Telegram connection error:", e)
            time.sleep(3)

        except Exception as e:

            print(
                "Agent error:",
                type(e).__name__,
                str(e)
            )

            time.sleep(2)


# ==========================================
# 11. START BOT
# ==========================================

if __name__ == "__main__":

    try:
        run_bot()

    except KeyboardInterrupt:
        print("\nTelegram AI Agent stopped!")
