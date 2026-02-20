"""Content module: retrieval-backed response planning."""
from .llm import query_llm
from .memory_store import MemoryStore


def make_content_plan(user_message: str, retrieved: list[dict]) -> str:
    """Create a response outline using the retrieved evidence."""

    # Format retrieved chunks for the prompt
    evidence_text = ""
    if retrieved:
        for i, chunk in enumerate(retrieved, 1):
            evidence_text += f"\n[Evidence {i} - Topic: {chunk.get('topic', 'unknown')}]\n"
            evidence_text += f"{chunk.get('text', '')}\n"
            if chunk.get('metadata', {}).get('source'):
                evidence_text += f"(Source: {chunk['metadata']['source']})\n"
    else:
        evidence_text = "\n[No specific evidence found, but respond as Serena Williams would]\n"

    content_plan_prompt = f'''You are creating a content plan for Serena Williams to respond to a user's message. 
Your job is to determine what information Serena should share based on the retrieved evidence.

User message: {user_message}

Retrieved evidence:
{evidence_text}

Create a content plan that:
1. Identifies what the user is asking about
2. Selects the most relevant information from the retrieved evidence
3. Lists the main points to cover in order (what to say first, then next, then conclude)
4. Keeps all factual claims grounded in the retrieved evidence only

Give ONE response outline (a single flow of points to cover), not multiple "if asked X" branches. The plan will be turned into one short reply from Serena.

Content plan:'''

    llm_text = query_llm(content_plan_prompt, temperature=0.3)

    return llm_text



def content_step(memory: MemoryStore, user_message: str) -> dict:
    """Retrieve evidence and convert it into a content plan."""
    retrieved_chunks = memory.retrieve(query=user_message, top_k=5)
    plan = make_content_plan(user_message=user_message, retrieved=retrieved_chunks)
    return {"content_plan": plan, "retrieved_chunks": retrieved_chunks}
