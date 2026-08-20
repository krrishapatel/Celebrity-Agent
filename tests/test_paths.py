"""The agent has to find its own index from any working directory.

These run in a subprocess from an unrelated cwd, which is the only way to catch a
default that was written relative to wherever python happened to be started.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_from(cwd, code):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )


def test_the_index_loads_from_an_unrelated_directory(tmp_path):
    result = run_from(tmp_path, (
        "from src.memory_store import load_memory_store;"
        "store = load_memory_store();"
        "print(len(store.chunks), len(store.embeddings))"
    ))

    assert result.returncode == 0, result.stderr
    chunks, embeddings = result.stdout.split()
    assert chunks == embeddings


def test_the_default_index_directory_does_not_move_with_the_cwd(tmp_path):
    code = "from src.memory_store import DEFAULT_INDEX_DIR; print(DEFAULT_INDEX_DIR)"

    here = run_from(REPO_ROOT, code)
    there = run_from(tmp_path, code)

    assert here.returncode == 0, here.stderr
    assert there.returncode == 0, there.stderr
    assert here.stdout == there.stdout
    assert Path(there.stdout.strip()).is_absolute()


def test_importing_the_agent_does_not_need_torch_or_the_mistral_sdk(tmp_path):
    # sentence-transformers and mistralai are imported where they are used, so the
    # tests, and a lint pass, need neither. If that regresses this import fails.
    result = run_from(tmp_path, (
        "import sys;"
        "import src.run_agent, src.memory_store, src.content_module, src.style_module, src.llm;"
        "loaded = [m for m in ('torch', 'sentence_transformers', 'mistralai', 'wikipedia')"
        " if m in sys.modules];"
        "print(loaded)"
    ))

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
