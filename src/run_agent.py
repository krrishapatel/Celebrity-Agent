"""Agent runner: wire memory, content, style, and chat loop."""

import random
import re

from .content_module import content_step
from .memory_store import DEFAULT_INDEX_DIR, load_memory_store
from .style_module import stylize

MAX_TURNS = 10

# Matched against the whole message, not searched for inside it. Substring
# matching ended the conversation on "What have you done since retiring?"
# because of "done", and on "Thanks, but I wanted to ask about Wimbledon"
# because of "thanks".
CLOSING_MESSAGES = frozenset({
    "bye", "goodbye", "see you", "see ya", "later", "farewell",
    "thanks", "thank you", "thank u", "thx", "appreciate it",
    "thats all", "thats it", "nothing else", "no more questions",
    "im done", "im finished", "done", "finished",
    "have a good day", "have a nice day", "take care",
    "ok", "okay", "cool", "nice", "got it", "alright", "sure",
})

# A short message opening with one of these is a sign-off: "thanks so much",
# "ok bye now". A long one is not: "thanks for that, so what about Venus".
CLOSING_OPENERS = (
    "bye", "goodbye", "see you", "see ya", "farewell",
    "thanks", "thank you", "thank u", "thx",
    "take care", "have a good", "have a nice", "gotta go", "got to go",
)

MAX_CLOSING_WORDS = 4


def normalize(user_message: str) -> str:
    """Lowercase, drop apostrophes and punctuation, collapse whitespace."""
    text = user_message.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def should_end(user_message: str) -> bool:
    """Determine if the conversation should end."""
    # A question wants an answer, whatever else is in it.
    if "?" in user_message:
        return False

    text = normalize(user_message)
    if not text:
        return False

    if text in CLOSING_MESSAGES:
        return True

    if len(text.split()) <= MAX_CLOSING_WORDS:
        for opener in CLOSING_OPENERS:
            if text == opener or text.startswith(opener + " "):
                return True

    return False


def add_signoff(response: str) -> str:
    """Add an in-character Serena signoff to the response."""
    signoffs = [
        "Take care of yourself. I mean that.",
        "Keep pushing. The world needs you at your best.",
        "Remember — champions are defined by how they get back up. Stay up.",
        "Go out there and prove somebody wrong today. Love.",
        "Never let anyone define your limits. That's my parting gift to you.",
    ]

    signoff = random.choice(signoffs)

    # Don't add signoff if response already ends with punctuation and seems complete
    if response.strip().endswith(('.', '!', '?')):
        return f"{response} {signoff}"
    else:
        return f"{response}. {signoff}"


def reply(memory_store, user_message: str, with_signoff: bool = False) -> str:
    """Turn one user message into Serena's reply."""
    result = content_step(memory=memory_store, user_message=user_message)
    response = stylize(content_plan=result["content_plan"])
    return add_signoff(response) if with_signoff else response


def run() -> None:
    """Run a basic CLI chat loop."""
    try:
        print("Loading memory store...")
        memory_store = load_memory_store()
        print(f"Loaded memory store from {DEFAULT_INDEX_DIR}")
        # Warm the embedding model up front so the first question isn't slow.
        # This is the multi-second torch import, so it goes after the file checks.
        if memory_store.embeddings is not None:
            print("Loading the embedding model...")
            _ = memory_store.model
        print("Serena Williams Agent ready! (Type your message or 'bye' to exit)\n")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'python -m src.memory_store' first to build the memory store.")
        return
    except ValueError as e:
        print(f"Error: {e}")
        return
    except ImportError as e:
        print(f"Error: a dependency is missing ({e}).")
        print("Install them with 'pip install -r requirements.txt'.")
        return

    conversation_turns = 0

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_message:
            continue

        conversation_turns += 1

        # Check if we should end (before processing, in case user says bye)
        if should_end(user_message):
            # Still process the message to give a final response
            print(f"Serena: {reply(memory_store, user_message, with_signoff=True)}")
            break

        print(f"Serena: {reply(memory_store, user_message)}")

        # Auto-end after a reasonable number of turns if no explicit goodbye
        if conversation_turns >= MAX_TURNS:
            print("\nSerena: I've enjoyed our conversation! Let's catch up again soon.")
            break


if __name__ == "__main__":
    run()
