from datetime import date
from pathlib import Path

import pytest

END = date(2026, 12, 11)


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory) -> Path:
    """Small, fast models trained once for the whole test run."""
    from app.train import main

    out = tmp_path_factory.mktemp("artifacts")
    main(["--quick", "--out", str(out)])
    return out
