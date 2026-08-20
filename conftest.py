"""Present so that `import src...` works under a bare `pytest` call.

With the default import mode, pytest puts the directory holding the topmost
conftest.py on sys.path. Without this file only `python -m pytest` worked, which
is the kind of difference that shows up first in CI.
"""
