"""Conversation control: when to end, and what gets appended when it does."""

import pytest

from src.run_agent import add_signoff, normalize, should_end

ENDS = [
    "bye",
    "Bye!",
    "goodbye",
    "thanks",
    "Thank you.",
    "thanks so much",
    "that's all",
    "That's it.",
    "I'm done",
    "ok",
    "Alright",
    "take care",
    "gotta go",
    "see ya later",
]

CONTINUES = [
    # Every one of these ended the conversation before, because the check looked
    # for a goodbye phrase anywhere inside the message.
    "What have you done since retiring?",
    "Thanks, but what I really want to know is about Venus",
    "I appreciate it, though I have one more thing to ask about Wimbledon",
    "That's it for tennis, tell me about Serena Ventures",
    "Are you finished with tennis for good",
    "Nothing else has ever driven you like the US Open, right?",
    "Do you have a good day planned",
    "Later in your career, what changed",
    "Tell me about your serve",
    "How did motherhood change your game?",
    # Short, and opens with a sign-off word, so only the question mark keeps the
    # conversation alive.
    "Thanks, what now?",
    "ok but why?",
    "bye or not?",
]


@pytest.mark.parametrize("message", ENDS)
def test_a_sign_off_ends_the_conversation(message):
    assert should_end(message) is True


@pytest.mark.parametrize("message", CONTINUES)
def test_a_question_does_not_end_the_conversation(message):
    assert should_end(message) is False


def test_an_empty_message_does_not_end_the_conversation():
    assert should_end("") is False
    assert should_end("   ") is False
    assert should_end("...") is False


def test_a_long_message_opening_with_thanks_keeps_going():
    # Short and polite is a sign-off. Long and polite is a follow-up question
    # without the question mark.
    assert should_end("thanks a lot") is True
    assert should_end("thanks a lot for that, now tell me about clay courts") is False


def test_normalize_strips_punctuation_and_case():
    assert normalize("I'm DONE!!") == "im done"
    assert normalize("that's... it") == "thats it"


def test_the_signoff_is_appended_to_the_response():
    out = add_signoff("I proved them wrong.")

    assert out.startswith("I proved them wrong.")
    assert len(out) > len("I proved them wrong.")


def test_an_unpunctuated_response_gets_a_full_stop_first():
    out = add_signoff("I proved them wrong")

    assert out.startswith("I proved them wrong. ")
