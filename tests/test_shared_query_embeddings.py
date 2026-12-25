"""Tests for shared_query_embeddings: ontology runs inside it share query encodes.

The mappers' query encodes -- ``create_embeddings`` of OntoMapST and OntoMapLM,
and the synonym stage's ``SynonymDict._encode`` -- go through ``shared_encode``.
Inside the block an encode identical to an earlier one (same model, whole list
and options) returns a copy of the first result, so results must not change.
"""
import threading
from types import SimpleNamespace

import faiss
import numpy as np
import pandas as pd
import pytest

from metaharmonizer.knowledge_db.synonym_dict import SynonymDict
from metaharmonizer.models.ontology_mapper_lm import OntoMapLM
from metaharmonizer.models.ontology_mapper_st import OntoMapST
from metaharmonizer.utils.embeddings import EmbeddingAdapter, shared_query_embeddings

QUERIES = ["lung", "breast", "colon"]

# One corpus split in two, as run_ontology_partitioned maps it: (labels, vectors).
PARTITIONS = [
    (["Lung Carcinoma", "Breast Carcinoma", "Colon Carcinoma"], np.eye(3)),
    (["lung cancer", "breast cancer", "colon cancer"], np.eye(3)[::-1]),
]


class _Model:
    """A SentenceTransformer stand-in that counts its encodes. A text's vector
    depends on the batch it is encoded in, as padding makes it in a real model,
    so vectors reused text by text would differ from a fresh encode."""

    tokenizer = None

    def __init__(self):
        self.calls = 0

    def to(self, device):
        return self

    def encode(self, texts, batch_size=32, normalize_embeddings=False, **kwargs):
        self.calls += 1
        vecs = np.array([[len(t), t.count("o"), 1.0] for t in texts], dtype="float32")
        vecs += 0.01 * len(texts) + 0.001 * batch_size
        if normalize_embeddings:
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs


class _LMAdapter:
    """The EmbeddingAdapter OntoMapLM builds per run around the shared model."""

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()


class _Cursor:
    def __init__(self, labels):
        self._rows = list(enumerate(labels))

    def execute(self, sql):
        return self

    def fetchall(self):
        return self._rows


def _mapper(cls, model, partition=PARTITIONS[0]):
    labels, vecs = partition
    index = faiss.IndexFlatIP(3)
    index.add(np.ascontiguousarray(vecs, dtype="float32"))
    m = cls.__new__(cls)
    m.query = QUERIES
    m._model = model if cls is OntoMapST else _LMAdapter(model)
    m._vs = SimpleNamespace(index=index, cursor=_Cursor(labels), table_name="corpus",
                            _ids=list(range(len(labels))))
    return m


def _synonyms(model):
    d = SynonymDict.__new__(SynonymDict)
    d.embedder = EmbeddingAdapter(model)
    return d


def _encode_st(model, texts=QUERIES):
    return _mapper(OntoMapST, model).create_embeddings(texts, convert_to_tensor=False)


@pytest.mark.parametrize("cls", [OntoMapST, OntoMapLM], ids=["st", "lm"])
def test_partitions_encode_the_queries_once_with_identical_results(cls):
    def map_partitions(model):
        return [_mapper(cls, model, p).get_match_results(top_k=2, test_or_prod="prod")
                for p in PARTITIONS]

    alone, shared = _Model(), _Model()
    expected = map_partitions(alone)
    with shared_query_embeddings():
        got = map_partitions(shared)

    assert (alone.calls, shared.calls) == (2, 1)
    for res, exp in zip(got, expected):
        pd.testing.assert_frame_equal(res, exp)


def test_a_different_list_is_encoded_again():
    """A vector depends on its batch, so vectors are never reused text by text."""
    model = _Model()
    with shared_query_embeddings():
        _encode_st(model)
        part = _encode_st(model, QUERIES[:1])

    assert model.calls == 2
    np.testing.assert_array_equal(part, _Model().encode(QUERIES[:1]))


def test_synonym_stage_reuses_its_own_encode():
    """The synonym stage encodes the same values with other options (batch size,
    normalization), so it must reuse its own vectors, not stage 2's."""
    model = _Model()
    with shared_query_embeddings():
        _encode_st(model)
        first = _synonyms(model)._encode(QUERIES)
        second = _synonyms(model)._encode(QUERIES)

    assert model.calls == 2
    expected = _synonyms(_Model())._encode(QUERIES)
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)


def test_each_caller_gets_its_own_copy():
    model = _Model()
    with shared_query_embeddings():
        first = _encode_st(model)
        first[:] = 0
        second = _encode_st(model)

    np.testing.assert_array_equal(second, _Model().encode(QUERIES))


def test_a_nested_block_joins_the_enclosing_one():
    model = _Model()
    with shared_query_embeddings():
        _encode_st(model)
        with shared_query_embeddings():
            _encode_st(model)
    _encode_st(model)

    # The first encode, and the one after the block.
    assert model.calls == 2


def test_concurrent_blocks_do_not_share():
    model = _Model()
    in_block, done = threading.Event(), threading.Event()

    def other_thread():
        with shared_query_embeddings():
            _encode_st(model)
            in_block.set()
            done.wait(timeout=30)

    worker = threading.Thread(target=other_thread)
    worker.start()
    assert in_block.wait(timeout=30)
    with shared_query_embeddings():
        _encode_st(model)
    done.set()
    worker.join()

    assert model.calls == 2
