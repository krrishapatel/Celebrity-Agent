# Serena Williams Conversational Agent

Built for CIS 1990: Designing AI Agents

A conversational agent that embodies Serena Williams, built with:

- **Memory Store**: Semantic search over curated information about Serena Williams
- **Content Module**: Grounded response planning based on retrieved evidence
- **Style Module**: Voice transformation to match Serena's distinctive speaking style
- **Chat Runner**: Interactive CLI for conversations with the agent

## Project layout

```text
celebrity_agent/
  README.md
  requirements.txt      # Runtime dependencies
  requirements-dev.txt  # What the tests need, which is much less
  data/
    index/
      index.json          # Memory chunks with metadata
      embeddings.npy      # Precomputed embeddings for semantic search
    sample_sources.json   # Example source format
    sample_index.json     # Example index format
  src/
    __init__.py
    memory_store.py       # Memory ingestion, indexing, and retrieval
    content_module.py     # Content planning from retrieved evidence
    style_module.py       # Stylization to Serena's voice
    run_agent.py          # Main chat loop
    llm.py                # Mistral API wrapper
  tests/
    test_memory_store.py  # Chunking, retrieval, index loading
    test_run_agent.py     # When the conversation ends
    test_style_and_content.py
    test_paths.py         # The agent finds its index from any directory
```

## Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Set your Mistral API key as an environment variable:

```bash
export MISTRAL_API_KEY="your_api_key_here"
```

3. Build the memory store (this will collect data and compute embeddings):

```bash
python -m src.memory_store
```

This will:
- Collect information about Serena Williams from Wikipedia and curated sources
- Chunk the text by paragraph with topic labels (career, motherhood, race, business, mental_health, advocacy)
- Compute embeddings for semantic search
- Save everything to `data/index/`

4. Run the agent:

```bash
python -m src.run_agent
```

The agent will load the memory store and start an interactive conversation. Type your messages and the agent will respond as Serena Williams. Type "bye" or "thanks" to end the conversation.

The index that ships in `data/index/` is already built, so step 3 is only needed
if you want to rebuild it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests need numpy and nothing else. The heavy dependencies are imported where
they are used, not at module level, so the retrieval, chunking and conversation
logic can be tested without downloading torch or holding an API key. That also
means the CLI no longer pays a multi-second model import just to tell you the
index is missing.

## Implementation Details

### Memory Store
- Uses Wikipedia API and curated sources covering Serena's career, advocacy, motherhood, business ventures, and more
- Chunks text by paragraph with automatic topic classification
- Uses sentence-transformers (all-MiniLM-L6-v2) for semantic embeddings
- Retrieves top-k most relevant chunks based on cosine similarity

### Content Module
- Parses user queries and retrieves relevant evidence
- Creates structured content plans using LLM prompting
- Ensures all factual claims are grounded in retrieved evidence

### Style Module
- Transforms content plans into Serena's authentic voice
- Captures her confident, direct style with frequent "I" statements
- Reflects her competitive mindset, advocacy themes, and references to being underestimated
- Preserves factual accuracy while matching her conversational patterns

### Conversation Management
- Detects natural conversation endpoints (goodbyes, thanks, etc.)
- A sign-off is matched against the whole message, not searched for inside it. "Thanks" ends the chat; "Thanks, but what about Venus" does not, and anything with a question mark never does
- Adds authentic sign-offs
- Auto-ends after 10 turns

## Notes on the index

- `data/index/` is committed, so it can go stale relative to the code. Both `load_memory_store` and `retrieve` refuse an index whose embedding count does not match its chunk count, instead of raising partway through a conversation.
- Retrieval scores by cosine similarity. all-MiniLM-L6-v2 returns unit-length vectors, so this matches what the shipped index was built for and stays correct if the model is changed.
- Topic labels in the committed index were produced by an earlier keyword pass. They are prompt metadata only; retrieval ranks on the embeddings.

## Known gaps

- The curated sources are quotes assembled by hand, not scraped. Only the Wikipedia page is fetched live.
- There is no check that a reply stuck to the retrieved evidence, so the style step can still drift.
- Conversation history is not fed back into retrieval, so each question is answered on its own.

## Notes

- The memory store needs to be built before running the agent
- First run of `build_memory_store()` will download the sentence transformer model (~90MB)
- The agent uses Mistral's API - ensure you have API credits and network access
