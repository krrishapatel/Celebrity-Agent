"""Prompt building and response cleanup, with the LLM call stubbed out."""

import src.content_module as content_module
import src.style_module as style_module
from src.memory_store import MemoryChunk, MemoryStore
from src.style_module import _clean_response


class TestCleanResponse:
    def test_a_leading_label_is_removed(self):
        assert _clean_response("**Serena's Response:** I won.") == "I won."
        assert _clean_response("Serena Response: I won.") == "I won."

    def test_stage_directions_are_removed(self):
        assert _clean_response("I won. (Pauses, smiles) And I meant it.") == "I won. And I meant it."

    def test_a_line_that_is_only_a_note_is_dropped(self):
        raw = "I won.\n(If asked for more, mention Venus.)\nThat's the truth."

        assert _clean_response(raw) == "I won. That's the truth."

    def test_whitespace_is_collapsed(self):
        assert _clean_response("  I   won.\n\n  Twice.  ") == "I won. Twice."

    def test_ordinary_parentheses_survive(self):
        # Only the meta ones go. A real aside is part of how she talks.
        assert _clean_response("I won in 2017 (my last one before Olympia).") == (
            "I won in 2017 (my last one before Olympia)."
        )


class TestContentStep:
    def stub(self, monkeypatch, module, captured):
        monkeypatch.setattr(module, "query_llm", lambda prompt, temperature=0.0: captured.append(prompt) or "PLAN")

    def test_the_prompt_carries_the_question_and_the_evidence(self, monkeypatch):
        prompts = []
        self.stub(monkeypatch, content_module, prompts)
        store = MemoryStore(chunks=[MemoryChunk(
            text="I love clay courts", topic="career", metadata={"source": "Interview"}
        )])

        result = content_module.content_step(memory=store, user_message="tell me about clay")

        assert result["content_plan"] == "PLAN"
        assert [c["text"] for c in result["retrieved_chunks"]] == ["I love clay courts"]
        assert "tell me about clay" in prompts[0]
        assert "I love clay courts" in prompts[0]
        assert "Source: Interview" in prompts[0]

    def test_an_empty_retrieval_says_so_instead_of_leaving_a_blank(self, monkeypatch):
        prompts = []
        self.stub(monkeypatch, content_module, prompts)

        content_module.content_step(memory=MemoryStore(), user_message="anything")

        assert "No specific evidence found" in prompts[0]

    def test_stylize_cleans_what_the_model_returns(self, monkeypatch):
        monkeypatch.setattr(
            style_module, "query_llm",
            lambda prompt, temperature=0.0: "**Serena's Response:** I proved them wrong.",
        )

        assert style_module.stylize(content_plan="PLAN") == "I proved them wrong."

    def test_the_style_prompt_includes_the_plan(self, monkeypatch):
        prompts = []
        self.stub(monkeypatch, style_module, prompts)

        style_module.stylize(content_plan="COVER THE COMEBACK")

        assert "COVER THE COMEBACK" in prompts[0]
