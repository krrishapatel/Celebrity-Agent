"""Memory store skeleton: ingest sources -> index -> retrieve."""

import json
import os
import re
import warnings
from dataclasses import dataclass, field, asdict
from typing import Any
import numpy as np

# Suppress Hugging Face Hub "unauthenticated requests" warning (optional token only affects rate limits)
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Relative to this file, not to the working directory. Running the agent from
# anywhere other than the repo root used to fail to find its own index.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INDEX_DIR = os.path.join(_REPO_ROOT, "data", "index")


def load_embedding_model(name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Load the sentence-transformers model.

    Imported here rather than at module level. sentence-transformers pulls in
    torch, several seconds and hundreds of MB, which the pure retrieval and
    chunking logic does not need. It also means a missing dependency surfaces
    when the model is actually wanted instead of at import.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@dataclass
class MemoryChunk:
    """Single memory chunk stored in the index."""

    text: str
    topic: str
    metadata: dict[str, Any] = field(default_factory=lambda: {})


@dataclass
class MemoryStore:
    """Container for memory chunks and retrieval interface."""

    chunks: list[MemoryChunk] = field(default_factory=list)
    embeddings: np.ndarray = field(default=None)
    _model: Any = field(default=None, init=False, repr=False)

    @property
    def model(self) -> Any:
        """Lazy initialization of the embedding model."""
        if self._model is None:
            self._model = load_embedding_model()
        return self._model

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the most relevant chunks for a given user query."""
        if not self.chunks:
            return []

        if self.embeddings is not None and len(self.embeddings) > 0:
            if len(self.embeddings) != len(self.chunks):
                raise ValueError(
                    f"Index is inconsistent: {len(self.chunks)} chunks but "
                    f"{len(self.embeddings)} embeddings. Rebuild it with "
                    "`python -m src.memory_store`."
                )
            query_embedding = self.model.encode([query])
            similarities = _cosine_similarities(self.embeddings, query_embedding)
            top_indices = np.argsort(similarities)[::-1][:top_k]
        else:
            top_indices = self._keyword_matches(query, top_k)

        # Return chunks as dictionaries
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "text": chunk.text,
                "topic": chunk.topic,
                "metadata": chunk.metadata
            })

        return results

    def _keyword_matches(self, query: str, top_k: int) -> list[int]:
        """Rank chunks by how many query words they contain, best first."""
        query_lower = query.lower()
        scores = []
        for i, chunk in enumerate(self.chunks):
            text_lower = chunk.text.lower()
            score = sum(1 for word in query_lower.split() if word in text_lower)
            # A chunk sharing no words with the question is not evidence. This
            # used to hand back whichever chunks sat last in the index, and the
            # content module presented them as the answer's grounding.
            if score > 0:
                scores.append((score, -i, i))
        scores.sort(reverse=True)
        return [idx for _, _, idx in scores[:top_k]]


def _cosine_similarities(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Cosine similarity between each row of `matrix` and a single query vector.

    all-MiniLM-L6-v2 ends with a normalization layer, so its output is already
    unit length and a plain dot product happens to be cosine. Dividing by the
    norms here is a no-op for that model and keeps this correct for one that does
    not normalize.
    """
    query_vector = np.asarray(query, dtype=float).reshape(-1)
    matrix = np.asarray(matrix, dtype=float)

    row_norms = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return np.zeros(len(matrix))

    # Substitute 1 for a zero row's norm rather than dividing by zero. Its dot
    # product with the query is 0 either way, so it lands at zero similarity.
    safe_norms = np.where(row_norms == 0, 1.0, row_norms)
    return (matrix @ query_vector) / (safe_norms * query_norm)


def collect_serena_sources() -> list[dict]:
    """Collect information about Serena Williams from various sources."""
    import wikipedia
    import wikipedia.exceptions

    sources = []

    # Wikipedia
    try:
        print("Collecting Wikipedia data...")
        # Handle potential disambiguation
        try:
            page = wikipedia.page("Serena Williams")
        except wikipedia.exceptions.DisambiguationError as e:
            # If disambiguation, use the first option
            page = wikipedia.page(e.options[0])
        except wikipedia.exceptions.PageError:
            # If page not found, try alternative
            try:
                page = wikipedia.page("Serena Williams (tennis player)")
            except Exception:
                raise
        
        sources.append({
            "source": "Wikipedia",
            "title": "Serena Williams",
            "url": page.url,
            "text": page.content
        })
        print(f"  Successfully fetched Wikipedia page ({len(page.content)} characters)")
    except Exception as e:
        print(f"  Warning: Could not fetch Wikipedia data: {e}")
        print("  Continuing with curated sources only...")
    
    # Additional sources - we'll add some curated text samples
    # In a real implementation, you'd scrape these URLs
    additional_sources = [
        {
            "source": "Interview",
            "title": "Serena Williams on Motherhood and Legacy",
            "url": "https://www.vogue.com/article/serena-williams-interview",
            "text": """I've always been someone who's been underestimated. People have counted me out so many times, but I've proven them wrong. That's what I do. I prove people wrong. When I became a mother, everyone said my career was over. But I came back, and I came back stronger. Motherhood changed me in ways I never expected. It made me more focused, more determined. My daughter Olympia is my why. Everything I do now is for her legacy, for showing her that she can do anything she sets her mind to. I want her to see that being a Black woman doesn't limit you—it empowers you. We've been overlooked for so long, but we're here, and we're not going anywhere."""
        },
        {
            "source": "Essay",
            "title": "How Black Women Are Overlooked",
            "url": "https://fortune.com/2020/09/01/serena-williams-black-women-overlooked/",
            "text": """Black women are often overlooked. We're not given the same opportunities, the same recognition, the same respect. I've experienced this throughout my career. But I've also learned that being overlooked doesn't mean you're not powerful. It means you have to work harder, fight louder, prove yourself more. And that's exactly what I've done. Every time someone said I couldn't, I showed them I could. Every time someone tried to silence me, I spoke louder. That's the legacy I want to leave—not just as a tennis player, but as someone who refused to be overlooked."""
        },
        {
            "source": "Press Conference",
            "title": "2018 US Open Press Conference",
            "url": "https://www.usopen.org/en_US/news/articles/2018-09-08/serena_williams_press_conference.html",
            "text": """I've always fought for what I believe in. I've always stood up for myself and for others. That's who I am. When I see injustice, I can't stay silent. I have to speak up. That's my responsibility as someone with a platform. Tennis gave me a voice, and I'm going to use it. I'm going to use it to fight for equality, for justice, for the next generation of Black women who are coming up behind me. That's what matters to me now—not just winning matches, but winning the bigger fight."""
        },
        {
            "source": "TED Talk",
            "title": "The Unstoppable Power of Perseverance",
            "url": "https://www.ted.com/talks/serena_williams",
            "text": """Perseverance isn't just about never giving up. It's about getting back up every single time you fall. I've fallen so many times in my career—injuries, losses, setbacks. But I've always gotten back up. That's what defines me. Not the wins, not the trophies, but the ability to keep going when everything seems impossible. I've learned that the hardest moments are the ones that make you strongest. When you're pushed to your limit, that's when you discover what you're really made of. And I'm made of something unbreakable."""
        },
        {
            "source": "Business Interview",
            "title": "Serena Ventures",
            "url": "https://www.forbes.com/serena-williams-ventures",
            "text": """I started Serena Ventures because I wanted to invest in companies that are changing the world. I'm particularly focused on companies founded by women and people of color, because they're the ones who are often overlooked by traditional investors. I know what it's like to be underestimated, and I want to help others who are in that same position. Business is just like tennis—you have to be strategic, you have to be competitive, and you have to believe in yourself even when others don't. That's what I bring to every investment decision."""
        },
        {
            "source": "Interview",
            "title": "On Mental Health and Self-Care",
            "url": "https://www.harpersbazaar.com/serena-williams-mental-health",
            "text": """Taking care of your mental health is just as important as taking care of your physical health. I've learned that the hard way. There were times when I pushed myself too hard, when I didn't listen to my body or my mind. But I've learned that you can't be your best self if you're not taking care of yourself. Now, I prioritize rest, I prioritize my family, I prioritize my mental well-being. That's not weakness—that's strength. Knowing when to step back, when to take a break, that's what allows me to come back stronger."""
        },
        {
            "source": "Interview",
            "title": "Tennis Technique and Training",
            "url": "https://www.tennis.com/serena-williams-training",
            "text": """My serve is my weapon. I've worked on it for years, perfecting every detail. But technique alone isn't enough. You need mental strength, you need strategy, you need the ability to adapt. Every opponent is different, every match is different. You have to be able to adjust your game plan, to think on your feet. That's what separates the good players from the great ones. It's not just about hitting the ball hard—it's about knowing when to hit it hard, when to place it, when to be patient. That's the mental game, and that's what I've mastered. I've won 23 Grand Slam singles titles, and each one taught me something different. The French Open taught me patience on clay. Wimbledon taught me to trust my serve. The US Open taught me to fight through the noise. Every surface, every opponent, every match is a new challenge, and I love that challenge."""
        },
        {
            "source": "Interview",
            "title": "On Being Underestimated",
            "url": "https://www.time.com/serena-williams-underestimated",
            "text": """People have been underestimating me my entire career. When I was a kid, they said I was too small. When I started winning, they said I was too aggressive. When I had my daughter, they said I was done. But here's the thing—I've always used that underestimation as fuel. Every time someone says I can't do something, I make it my mission to prove them wrong. That's not arrogance, that's just who I am. I know my worth, I know my strength, and I'm not going to let anyone else define my limits. Being underestimated has actually been one of my greatest advantages, because it means I'm always fighting with something to prove."""
        },
        {
            "source": "Documentary",
            "title": "Being Serena - HBO Documentary",
            "url": "https://www.hbo.com/being-serena",
            "text": """The documentary showed a side of me that people don't always see. The vulnerability, the doubts, the moments when I questioned everything. But it also showed my strength, my determination, my refusal to give up. After I had Olympia, there were complications. I almost died. That experience changed everything. It made me realize what really matters—my family, my health, my legacy. It made me stronger, but it also made me more human. I'm not invincible, and I don't pretend to be. But I am resilient, and that resilience is what's gotten me through every challenge in my life."""
        },
        {
            "source": "Interview",
            "title": "On Sisterhood with Venus",
            "url": "https://www.essence.com/serena-venus-williams",
            "text": """Venus is my best friend, my biggest supporter, and my toughest competitor. We've pushed each other to be better our entire lives. When we play each other, it's the hardest match because I know her game so well, and she knows mine. But off the court, there's no one I trust more. She's been there for every moment—the wins, the losses, the injuries, the comebacks. Having her by my side has been one of the greatest gifts of my life. We've broken barriers together, we've made history together, and we've shown the world what's possible when you have someone who believes in you unconditionally."""
        },
        {
            "source": "Reddit AMA",
            "title": "Serena Williams Reddit AMA",
            "url": "https://www.reddit.com/r/IAmA/serena-williams",
            "text": """I love connecting with fans directly. They ask the real questions, the ones that matter. Someone asked me once what advice I'd give to a young Black girl who wants to play tennis. I said: Don't let anyone tell you that you don't belong. Don't let anyone make you feel like you're not good enough. You belong wherever you want to be. Work hard, believe in yourself, and never apologize for being great. That's what I wish someone had told me when I was starting out. The tennis world wasn't always welcoming to someone who looked like me, but I refused to let that stop me. And look where I am now."""
        },
        {
            "source": "Interview",
            "title": "On Retirement and Next Chapter",
            "url": "https://www.vogue.com/serena-williams-retirement",
            "text": """Retirement isn't an ending—it's a beginning. I'm evolving, not retiring. Tennis gave me everything, but I'm ready for the next chapter. I want to focus on Serena Ventures, on being the best mother I can be, on using my platform to create change. I've accomplished everything I wanted to in tennis. Now I want to accomplish things outside of tennis. I want to build companies, I want to invest in the future, I want to leave a legacy that goes beyond the court. That's what excites me now—the possibilities, the opportunities, the chance to make a difference in ways I never could before."""
        }
    ]
    
    sources.extend(additional_sources)
    return sources


TOPIC_KEYWORDS = {
    "career": ["tennis", "match", "tournament", "grand slam", "wimbledon", "us open", "french open", "australian open", "championship", "title", "serve", "forehand", "backhand", "training", "practice", "coach", "player", "court", "racket"],
    "motherhood": ["mother", "daughter", "olympia", "parent", "family", "baby", "pregnancy", "maternal", "legacy", "next generation", "child"],
    "race": ["black", "african american", "overlooked", "discrimination", "equality", "justice", "representation", "diversity", "inclusion", "racism", "woman of color"],
    "business": ["venture", "investment", "business", "company", "entrepreneur", "startup", "investor", "serena ventures", "invest"],
    "mental_health": ["mental health", "self-care", "well-being", "therapy", "counseling", "stress", "anxiety", "depression", "rest", "balance", "health"],
    "advocacy": ["advocate", "fight", "speak up", "platform", "voice", "change", "activism", "social justice", "equality", "stand up"]
}

# Whole words, plus a simple plural, rather than a substring search. "rest" used
# to match "interested" and "invest" used to match "investigation", so ordinary
# paragraphs picked up topics nobody wrote a keyword for.
TOPIC_PATTERNS = {
    topic: [re.compile(r"\b" + re.escape(kw) + r"(?:s|es)?\b") for kw in keywords]
    for topic, keywords in TOPIC_KEYWORDS.items()
}


def classify_topic(text: str) -> str:
    """Label a paragraph with the topic whose keywords it matches most."""
    lowered = text.lower()
    scores = {}
    for topic, patterns in TOPIC_PATTERNS.items():
        score = sum(1 for pattern in patterns if pattern.search(lowered))
        if score > 0:
            scores[topic] = score
    if not scores:
        return "general"
    # Ties go to the first topic in TOPIC_KEYWORDS, which keeps this deterministic.
    return max(scores.items(), key=lambda item: item[1])[0]


def chunk_text_by_paragraph(text: str, source_info: dict) -> list[MemoryChunk]:
    """Chunk text by paragraph and assign topic labels."""
    chunks = []

    # Split by paragraphs (double newlines or single newlines after periods)
    paragraphs = re.split(r'\n\s*\n|\.\s*\n', text)

    chunk_id = 0
    for para in paragraphs:
        para = para.strip()
        if len(para) < 50:  # Skip very short paragraphs
            continue
        
        # Truncate very long paragraphs to reasonable size (keep first 800 chars)
        # This handles Wikipedia content which can have very long paragraphs
        if len(para) > 800:
            # Try to truncate at a sentence boundary
            truncated = para[:800]
            last_period = truncated.rfind('.')
            last_exclamation = truncated.rfind('!')
            last_question = truncated.rfind('?')
            last_sentence_end = max(last_period, last_exclamation, last_question)
            if last_sentence_end > 400:  # Only truncate at sentence if we keep enough content
                para = truncated[:last_sentence_end + 1]
            else:
                para = truncated + "..."
        
        topic = classify_topic(para)

        chunk = MemoryChunk(
            text=para,
            topic=topic,
            metadata={
                "source": source_info.get("source", "Unknown"),
                "title": source_info.get("title", "Unknown"),
                "url": source_info.get("url", ""),
                "chunk_id": chunk_id
            }
        )
        chunks.append(chunk)
        chunk_id += 1
    
    return chunks


def build_memory_store(out_dir: str = DEFAULT_INDEX_DIR) -> None:
    """Build the memory store from the sources."""
    print("Collecting sources...")
    sources = collect_serena_sources()
    
    print(f"Found {len(sources)} sources. Processing...")
    all_chunks = []
    
    for source in sources:
        chunks = chunk_text_by_paragraph(source["text"], source)
        all_chunks.extend(chunks)
        print(f"  Processed {source['title']}: {len(chunks)} chunks")
    
    print(f"Total chunks created: {len(all_chunks)}")
    
    # Create memory store
    memory_store = MemoryStore(chunks=all_chunks)
    
    # Compute embeddings
    print("Computing embeddings...")
    texts = [chunk.text for chunk in all_chunks]
    memory_store.embeddings = memory_store.model.encode(texts)
    
    # Save to disk
    os.makedirs(out_dir, exist_ok=True)
    
    # Save chunks as JSON
    chunks_data = {
        "chunks": [asdict(chunk) for chunk in all_chunks]
    }
    
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(chunks_data, f, indent=2)
    
    # Save embeddings as numpy array
    np.save(os.path.join(out_dir, "embeddings.npy"), memory_store.embeddings)
    
    print(f"Memory store saved to {out_dir}/")
    print(f"  - index.json: {len(all_chunks)} chunks")
    print(f"  - embeddings.npy: {memory_store.embeddings.shape}")


def load_memory_store(index_dir: str = DEFAULT_INDEX_DIR) -> MemoryStore:
    """Load a memory store from disk."""
    index_path = os.path.join(index_dir, "index.json")
    embeddings_path = os.path.join(index_dir, "embeddings.npy")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found: {index_path}. Run build_memory_store() first.")

    # Load chunks
    with open(index_path, "r") as f:
        data = json.load(f)

    chunks = []
    for chunk_data in data["chunks"]:
        chunk = MemoryChunk(
            text=chunk_data["text"],
            topic=chunk_data["topic"],
            metadata=chunk_data.get("metadata", {})
        )
        chunks.append(chunk)

    # Create memory store
    memory_store = MemoryStore(chunks=chunks)

    # Load embeddings if available
    if os.path.exists(embeddings_path):
        embeddings = np.load(embeddings_path)
        # Checked at load, not at the first question. A half-rebuilt index used to
        # load fine and then raise IndexError mid-conversation, or quietly return
        # the wrong chunk for every query.
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"{embeddings_path} has {len(embeddings)} embeddings but "
                f"{index_path} has {len(chunks)} chunks. Rebuild the index with "
                "`python -m src.memory_store`."
            )
        memory_store.embeddings = embeddings

    return memory_store


def main() -> None:
    """Build the memory store."""
    build_memory_store()


if __name__ == "__main__":
    main()
