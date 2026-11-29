"""Write complete artifacts before replacing the destination."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=f".{path.name}.",
            encoding="utf-8", newline="", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
