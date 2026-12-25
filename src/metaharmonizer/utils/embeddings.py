import copy
from contextlib import contextmanager
from contextvars import ContextVar
from typing import List, Any, Callable, Iterator
import numpy as np
from transformers import AutoTokenizer

import torch

# (model, texts, options) -> embeddings encoded inside shared_query_embeddings().
_shared_embeddings: ContextVar[dict | None] = ContextVar(
    "metaharmonizer_shared_query_embeddings", default=None)


@contextmanager
def shared_query_embeddings() -> Iterator[None]:
    """Let ontology-mapping runs inside the block share their query embeddings.

    Mapping the same values against several corpora takes one ``OntoMapEngine``
    run per ontology or corpus unit (as ``run_ontology_partitioned`` does).
    Each run encodes the values that exact matching leaves (stage 2) and the
    low-scoring ones (synonym stage), so runs whose corpora leave the same
    values encode the same lists. Inside this block, a list encoded again with
    the same model and options gets a copy of the first result instead of
    running the model again.

    Lists are matched whole, never text by text: a text's vector can change
    with the batch it is encoded in, so whole-list reuse keeps results
    bit-identical. The cache lives in a context variable, so blocks in other
    threads or asyncio tasks never see it; a nested block joins the enclosing
    one, and the cache is dropped when the outermost block exits.
    """
    if _shared_embeddings.get() is not None:
        yield
        return
    token = _shared_embeddings.set({})
    try:
        yield
    finally:
        _shared_embeddings.reset(token)


def shared_encode(model: Any, texts: List[str], options: tuple,
                  encode: Callable[[], Any]) -> Any:
    """Return ``encode()``. Inside :func:`shared_query_embeddings` it runs once
    per ``model``, whole ``texts`` and ``options``, and every caller gets a copy.

    ``options`` must name the call site and anything else that changes the
    vectors, so that different encodes of the same texts are never shared.
    """
    cache = _shared_embeddings.get()
    if cache is None:
        return encode()
    key = (model, tuple(texts), options)
    if key not in cache:
        cache[key] = encode()
    # A copy, so one caller changing its embeddings can't change another's.
    return copy.deepcopy(cache[key])


class EmbeddingAdapter:
    """
    Embedding adapter that exposes embed_documents / embed_query over two
    backends, selected by om_strategy:
    - "st": a SentenceTransformer (uses model.encode with L2 normalization)
    - "lm": a raw HuggingFace AutoModel (CLS-token pooling + manual L2 norm)
    """

    def __init__(self, model: Any, om_strategy: str = "st"):
        self.model = model
        self.strategy = om_strategy
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.strategy == "lm":
            if not hasattr(self.model.config, "name_or_path"):
                raise ValueError(
                    "For LM strategy, model must have a config with 'name_or_path' attribute"
                )
            model_id = getattr(self.model.config, "name_or_path", None)
            if model_id is None:
                raise ValueError(
                    "Cannot infer model_id from model.config.name_or_path")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model.to(self.device).eval()
        else:
            if not hasattr(self.model, "tokenizer"):
                raise ValueError("Model does not have a tokenizer attribute")

            self.tokenizer = getattr(self.model, "tokenizer", None)
            self.model.to(self.device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.strategy == "lm":
            # CLS pooling
            enc = self.tokenizer(texts,
                                 padding="max_length",
                                 max_length=64,
                                 truncation=True,
                                 return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**enc)

            hidden = getattr(outputs, "last_hidden_state", outputs[0])
            cls_emb = hidden[:, 0, :].cpu().numpy()  # shape (bs, dim)

            if not getattr(self.model, "_is_normalized", False):
                norms = np.linalg.norm(cls_emb, axis=1, keepdims=True) + 1e-12
                cls_emb = cls_emb / norms

            return cls_emb.tolist()
        else:
            embs = self.model.encode(texts,
                                     normalize_embeddings=True,
                                     batch_size=16,
                                     show_progress_bar=False,
                                     device=self.device)

            return embs.tolist()

    def embed_query(self, text: str) -> List[float]:
        if self.strategy == "lm":
            # CLS pooling for single query, can be optimized later
            return self.embed_documents([text])[0]

        if hasattr(self.model, "encode"):
            emb = self.model.encode([text],
                                    normalize_embeddings=True,
                                    batch_size=16,
                                    show_progress_bar=False,
                                    device=self.device)[0]
            return emb.tolist()
        if hasattr(self.model, "embed_query"):
            return self.model.embed_query(text)
        raise NotImplementedError(
            f"{self.model.__class__.__name__} not supported for query embeddings"
        )
