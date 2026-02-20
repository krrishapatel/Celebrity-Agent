"""Agent runner: wire memory, content, style, and chat loop."""

from .content_module import content_step
from .memory_store import load_memory_store
from .style_module import stylize


def should_end(user_message: str) -> bool:
    """Determine if the conversation should end."""
    user_lower = user_message.lower().strip()
    
    # Explicit goodbye phrases
    goodbye_phrases = [
        "bye", "goodbye", "see you", "see ya", "later", "farewell",
        "thanks", "thank you", "thank u", "thx", "appreciate it",
        "that's all", "that's it", "nothing else", "no more questions",
        "i'm done", "i'm finished", "done", "finished",
        "have a good day", "have a nice day", "take care"
    ]
    
    # Check if message contains any goodbye phrase
    for phrase in goodbye_phrases:
        if phrase in user_lower:
            return True
    
    # Check if it's just a simple acknowledgment
    simple_acks = ["ok", "okay", "cool", "nice", "got it", "alright", "sure"]
    if user_lower in simple_acks:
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
    
    import random
    signoff = random.choice(signoffs)
    
    # Don't add signoff if response already ends with punctuation and seems complete
    if response.strip().endswith(('.', '!', '?')):
        return f"{response} {signoff}"
    else:
        return f"{response}. {signoff}"


def run() -> None:
    """Run a basic CLI chat loop."""
    try:
        print("Loading memory store...")
        memory_store = load_memory_store()
        print(f"Loaded memory store from data/index/")
        print("Serena Williams Agent ready! (Type your message or 'bye' to exit)\n")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'python -m src.memory_store' first to build the memory store.")
        return

    conversation_turns = 0
    
    while True:
        user_message = input("You: ").strip()
        if not user_message:
            continue

        conversation_turns += 1
        
        # Check if we should end (before processing, in case user says bye)
        if should_end(user_message):
            # Still process the message to give a final response
            result = content_step(memory=memory_store, user_message=user_message)
            content_plan = result["content_plan"]
            response = stylize(content_plan=content_plan)
            response = add_signoff(response)
            print(f"Serena: {response}")
            break

        result = content_step(memory=memory_store, user_message=user_message)
        content_plan = result["content_plan"]
        response = stylize(content_plan=content_plan)

        print(f"Serena: {response}")
        
        # Auto-end after a reasonable number of turns if no explicit goodbye
        if conversation_turns >= 10:
            print("\nSerena: I've enjoyed our conversation! Let's catch up again soon.")
            break


if __name__ == "__main__":
    run()
