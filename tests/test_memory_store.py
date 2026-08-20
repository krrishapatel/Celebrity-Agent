"""Chunking, retrieval and index loading.

None of this needs torch or a network call, which is the point: the modules
import the heavy dependencies lazily so the logic can be tested on its own.
"""

import json

import numpy as np
import pytest

from src.memory_store import (
    DEFAULT_INDEX_DIR,
    _cosine_similarities,
    MemoryChunk,
    MemoryStore,
    chunk_text_by_paragraph,
    classify_topic,
    load_memory_store,
)

SOURCE = {"source": "Interview", "title": "A Title", "url": "https://example.com"}


class FakeModel:
    """Stands in for the sentence transformer. Returns the vector it was told to."""

    def __init__(self, vector):
        self.vector = vector
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        return np.array([self.vector], dtype=float)


def store_with(vectors, texts=None):
    texts = texts or [f"chunk {i}" for i in range(len(vectors))]
    chunks = [MemoryChunk(text=t, topic="career") for t in texts]
    return MemoryStore(chunks=chunks, embeddings=np.array(vectors, dtype=float))


class TestChunking:
    def test_short_paragraphs_are_skipped(self):
        text = "Too short.\n\n" + "x" * 60

        chunks = chunk_text_by_paragraph(text, SOURCE)

        assert len(chunks) == 1
        assert chunks[0].text == "x" * 60

    def test_topics_come_from_keyword_counts(self):
        tennis = "I won the tournament at Wimbledon after a long training block on court. " * 2
        business = "I started a venture to invest in every company founded by an entrepreneur. " * 2

        assert chunk_text_by_paragraph(tennis, SOURCE)[0].topic == "career"
        assert chunk_text_by_paragraph(business, SOURCE)[0].topic == "business"

    def test_a_paragraph_with_no_keywords_is_general(self):
        text = "Words about nothing in particular, repeated to clear the length floor. " * 2

        assert chunk_text_by_paragraph(text, SOURCE)[0].topic == "general"

    def test_a_keyword_inside_a_longer_word_does_not_count(self):
        # "rest" is a mental_health keyword and used to match "interested".
        # "invest" is a business keyword and used to match "investigation".
        assert classify_topic("I was interested in the investigation") == "general"

    def test_a_plural_keyword_still_counts(self):
        assert classify_topic("I played two matches") == "career"
        assert classify_topic("I back ventures run by founders") == "business"

    def test_the_topic_with_the_most_keywords_wins(self):
        assert classify_topic("my daughter Olympia is my family") == "motherhood"

    def test_metadata_carries_the_source_and_a_running_id(self):
        text = ("a" * 60) + "\n\n" + ("b" * 60)

        chunks = chunk_text_by_paragraph(text, SOURCE)

        assert [c.metadata["chunk_id"] for c in chunks] == [0, 1]
        assert chunks[0].metadata["source"] == "Interview"
        assert chunks[0].metadata["url"] == "https://example.com"

    def test_a_long_paragraph_is_cut_at_a_sentence_end(self):
        text = ("word " * 100) + ". " + ("tail " * 100)

        chunk = chunk_text_by_paragraph(text, SOURCE)[0]

        assert len(chunk.text) <= 801
        assert chunk.text.endswith(".")

    def test_a_long_paragraph_with_no_sentence_end_is_marked_as_cut(self):
        text = "word " * 400

        chunk = chunk_text_by_paragraph(text, SOURCE)[0]

        assert chunk.text.endswith("...")

    def test_missing_source_fields_fall_back(self):
        chunk = chunk_text_by_paragraph("z" * 60, {})[0]

        assert chunk.metadata["source"] == "Unknown"
        assert chunk.metadata["url"] == ""


class TestRetrieve:
    def test_an_empty_store_retrieves_nothing(self):
        assert MemoryStore().retrieve("anything") == []

    def test_the_closest_embedding_comes_first(self):
        store = store_with([[1.0, 0.0], [0.0, 1.0]])
        store._model = FakeModel([0.9, 0.1])

        results = store.retrieve("q", top_k=2)

        assert [r["text"] for r in results] == ["chunk 0", "chunk 1"]

    def test_ranking_ignores_vector_length(self):
        # Cosine, not a raw dot product. Chunk 0 points mostly the wrong way but
        # is long, so a raw dot product ranks it first: 3.0 against 0.9. By angle
        # chunk 1 is the match: 0.29 against 0.90. The shipped index is unit
        # length so this only bites if the model is swapped for one that does not
        # normalize, which is exactly when the wrong answer would be silent.
        store = store_with([[3.0, 10.0], [0.9, 0.4359]])
        store._model = FakeModel([1.0, 0.0])

        results = store.retrieve("q", top_k=1)

        assert results[0]["text"] == "chunk 1"

    def test_a_zero_query_vector_scores_everything_at_zero(self):
        # Rather than dividing by it and ranking on nan.
        similarities = _cosine_similarities(
            np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.0, 0.0]])
        )

        assert np.allclose(similarities, 0.0)

    def test_a_zero_chunk_vector_scores_zero_rather_than_nan(self):
        similarities = _cosine_similarities(
            np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[1.0, 0.0]])
        )

        assert np.isfinite(similarities).all()
        assert similarities[0] == 0.0
        assert similarities[1] == 1.0

    def test_top_k_bounds_the_results(self):
        store = store_with([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]])
        store._model = FakeModel([1.0, 0.0])

        assert len(store.retrieve("q", top_k=2)) == 2

    def test_a_zero_vector_query_does_not_divide_by_zero(self):
        store = store_with([[1.0, 0.0], [0.0, 1.0]])
        store._model = FakeModel([0.0, 0.0])

        assert len(store.retrieve("q", top_k=2)) == 2

    def test_a_mismatched_index_is_refused_rather_than_answered(self):
        store = MemoryStore(
            chunks=[MemoryChunk(text="one", topic="career")],
            embeddings=np.array([[1.0, 0.0], [0.0, 1.0]]),
        )
        store._model = FakeModel([1.0, 0.0])

        with pytest.raises(ValueError, match="inconsistent"):
            store.retrieve("q")

    def test_the_result_shape_is_text_topic_metadata(self):
        store = store_with([[1.0, 0.0]])
        store._model = FakeModel([1.0, 0.0])

        assert set(store.retrieve("q")[0]) == {"text", "topic", "metadata"}


class TestKeywordFallback:
    def test_it_matches_on_shared_words_when_there_are_no_embeddings(self):
        store = MemoryStore(chunks=[
            MemoryChunk(text="I love clay courts", topic="career"),
            MemoryChunk(text="Serena Ventures invests early", topic="business"),
        ])

        results = store.retrieve("tell me about clay", top_k=1)

        assert results[0]["text"] == "I love clay courts"

    def test_a_question_sharing_no_words_retrieves_nothing(self):
        # It used to return whichever chunks sat last in the index, and the
        # content module presents whatever it gets as the grounding for the reply.
        store = MemoryStore(chunks=[
            MemoryChunk(text="I love clay courts", topic="career"),
            MemoryChunk(text="Serena Ventures invests early", topic="business"),
        ])

        assert store.retrieve("zzzz", top_k=2) == []

    def test_ties_break_toward_the_earlier_chunk(self):
        store = MemoryStore(chunks=[
            MemoryChunk(text="clay", topic="career"),
            MemoryChunk(text="clay", topic="career"),
        ])

        assert store.retrieve("clay", top_k=1)[0]["topic"] == "career"
        assert len(store.retrieve("clay", top_k=2)) == 2


class TestLoad:
    def write_index(self, path, chunks, embeddings=None):
        path.mkdir(parents=True, exist_ok=True)
        (path / "index.json").write_text(json.dumps({"chunks": chunks}))
        if embeddings is not None:
            np.save(path / "embeddings.npy", np.array(embeddings, dtype=float))

    def test_a_missing_index_says_how_to_build_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="build_memory_store"):
            load_memory_store(str(tmp_path))

    def test_it_loads_chunks_and_embeddings(self, tmp_path):
        self.write_index(
            tmp_path,
            [{"text": "a", "topic": "career", "metadata": {"source": "X"}}],
            [[1.0, 0.0]],
        )

        store = load_memory_store(str(tmp_path))

        assert [c.text for c in store.chunks] == ["a"]
        assert store.embeddings.shape == (1, 2)

    def test_a_chunk_with_no_metadata_still_loads(self, tmp_path):
        self.write_index(tmp_path, [{"text": "a", "topic": "career"}])

        assert load_memory_store(str(tmp_path)).chunks[0].metadata == {}

    def test_an_index_without_embeddings_falls_back_to_keywords(self, tmp_path):
        self.write_index(tmp_path, [{"text": "clay courts", "topic": "career"}])

        store = load_memory_store(str(tmp_path))

        assert store.embeddings is None
        assert store.retrieve("clay")[0]["text"] == "clay courts"

    def test_a_stale_index_is_rejected_at_load(self, tmp_path):
        # Two chunks, three embeddings. This used to load without complaint and
        # then raise IndexError partway through a conversation.
        self.write_index(
            tmp_path,
            [{"text": "a", "topic": "career"}, {"text": "b", "topic": "career"}],
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        )

        with pytest.raises(ValueError, match="Rebuild the index"):
            load_memory_store(str(tmp_path))

    def test_loading_does_not_pull_in_the_embedding_model(self, tmp_path):
        # The model import costs seconds and hundreds of MB. Loading an index
        # should not pay for it, and this test would need torch installed if it
        # did.
        self.write_index(tmp_path, [{"text": "a", "topic": "career"}], [[1.0, 0.0]])

        store = load_memory_store(str(tmp_path))

        assert store._model is None


class TestShippedIndex:
    def test_the_committed_index_is_consistent(self):
        # The index is committed, so the repo can ship a broken one. This is the
        # check that would have caught it.
        store = load_memory_store()

        assert len(store.chunks) > 0
        assert len(store.embeddings) == len(store.chunks)

    def test_the_committed_embeddings_are_unit_length(self):
        # all-MiniLM-L6-v2 normalizes its output. If a rebuild with a different
        # model ever changed that, retrieval would still be cosine, but this
        # records what the index actually contains.
        store = load_memory_store()
        norms = np.linalg.norm(store.embeddings, axis=1)

        assert np.allclose(norms, 1.0, atol=1e-4)

    def test_the_default_index_directory_is_not_relative_to_the_cwd(self):
        import os

        assert os.path.isabs(DEFAULT_INDEX_DIR)
