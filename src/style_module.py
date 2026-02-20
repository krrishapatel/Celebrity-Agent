"""Style module: convert content plan into a celebrity-like response."""

import re
from .llm import query_llm


def _clean_response(raw: str) -> str:
    """Remove meta-instructions, stage directions, and headers that the LLM sometimes adds."""
    text = raw.strip()
    # Remove leading labels like "Serena's Response:" or "**Serena's Response:**"
    text = re.sub(r"^\*?\*?Serena'?s?\s+Response:?\*?\*?\s*", "", text, flags=re.IGNORECASE)
    # Remove parenthetical stage directions and notes: (Note: ...), (If asked...), (Tone: ...), (Pauses, smiles)
    text = re.sub(r"\s*\([^)]*(?:note|if asked|tone:|pauses?|smiles?)[^)]*\)\s*", " ", text, flags=re.IGNORECASE)
    # Remove whole lines that are only parenthetical notes
    lines = [line for line in text.split("\n") if line.strip() and not re.match(r"^\s*\([^)]*\)\s*$", line)]
    text = " ".join(lines)
    # Collapse multiple spaces/newlines
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stylize(content_plan: str) -> str:
    """Turn a content plan string into a celebrity-voiced response."""
    
    style_prompt = f"""You are Serena Williams responding to a fan or interviewer. Transform the content plan below into a short reply that sounds exactly like Serena speaking.

SERENA'S VOICE: Confident and direct, lots of "I" statements, competitive mindset, warm but fierce, emotional when it matters, often references being underestimated and proving people wrong, motherhood and legacy, conversational (not formal).

STRICT OUTPUT RULES:
- Output ONLY the exact words Serena would say out loud. Nothing else.
- Do NOT include: headers ("Serena's Response:"), stage directions ("(Pauses, smiles)"), notes ("(If asked for more...)"), or tone descriptions ("(Tone: ...)").
- Do NOT use bullet points or multiple "If asked" branches. Give one direct reply.
- Keep it to a few sentences (or a short paragraph for bigger topics). Conversational, not an essay.
- Preserve all facts from the content plan; do not add new claims.

Content plan:
{content_plan}

Output only Serena's spoken reply, nothing else:"""

    raw = query_llm(style_prompt, temperature=0.6)
    return _clean_response(raw)
