import asyncio
import logging
from pathlib import Path

import pytest

from lcc.index import load_retriever
from lcc.ingest.loaders import load_corpus

DATA = Path(__file__).resolve().parents[1] / "data"

for n in ("autogen_core", "autogen_agentchat", "autogen_core.events"):
    logging.getLogger(n).setLevel(logging.WARNING)


@pytest.fixture(scope="session")
def chunks():
    return load_corpus(DATA)


@pytest.fixture(scope="session")
def retriever():
    return load_retriever(DATA)


def run(coro):
    return asyncio.run(coro)
