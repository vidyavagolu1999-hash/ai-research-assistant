import os
import shutil

import pytest
from fastapi.testclient import TestClient

os.environ["DATABASE_URL"] = "sqlite:///./data/test.db"
os.environ["CHROMA_PERSIST_DIR"] = "./data/test_chroma"

from app.main import app  # noqa: E402
from app.db.database import engine  # noqa: E402


@pytest.fixture(scope="function")
def client():
    engine.dispose()
    if os.path.exists("./data/test.db"):
        os.remove("./data/test.db")
    if os.path.exists("./data/test_chroma"):
        shutil.rmtree("./data/test_chroma")
    with TestClient(app) as c:
        yield c
    engine.dispose()
