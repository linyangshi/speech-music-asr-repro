from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SemanticGraph:
    vocab: dict[str, int]
    adjacency: torch.Tensor


def build_vocab(texts: list[str], min_count: int = 1) -> dict[str, int]:
    """Build a deterministic character vocabulary."""

    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(ch for ch in text.strip() if not ch.isspace())
    chars = sorted(ch for ch, count in counts.items() if count >= min_count)
    return {ch: idx for idx, ch in enumerate(chars)}


def build_character_graph(
    texts: list[str],
    vocab: dict[str, int] | None = None,
    lexicon: list[str] | None = None,
    lexicon_boost: float = 2.0,
    min_count: int = 1,
) -> SemanticGraph:
    """Build the directed weighted Chinese-character semantic graph."""

    vocab = build_vocab(texts, min_count=min_count) if vocab is None else dict(vocab)
    edge_weights: defaultdict[tuple[int, int], float] = defaultdict(float)
    for text in texts:
        chars = [ch for ch in text.strip() if ch in vocab]
        for left, right in zip(chars, chars[1:], strict=False):
            edge_weights[(vocab[left], vocab[right])] += 1.0

    if lexicon:
        for word in lexicon:
            chars = [ch for ch in word.strip() if ch in vocab]
            for left, right in zip(chars, chars[1:], strict=False):
                edge_weights[(vocab[left], vocab[right])] += lexicon_boost

    adjacency = torch.zeros(len(vocab), len(vocab), dtype=torch.float32)
    for (src, dst), weight in edge_weights.items():
        adjacency[src, dst] = weight
    return SemanticGraph(vocab=vocab, adjacency=adjacency)


def row_normalize(adjacency: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row-normalize a weighted adjacency matrix."""

    return adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(eps)


def ppmi_embeddings(adjacency: torch.Tensor, embedding_dim: int = 128, eps: float = 1e-8) -> torch.Tensor:
    """Small deterministic graph embedding baseline using PPMI + SVD.

    This is not a replacement for DeepWalk/MGAE in final experiments, but it is a
    reproducible offline embedding baseline for smoke tests and ablations.
    """

    cooc = adjacency + adjacency.transpose(0, 1)
    total = cooc.sum().clamp_min(eps)
    row = cooc.sum(dim=1, keepdim=True).clamp_min(eps)
    col = cooc.sum(dim=0, keepdim=True).clamp_min(eps)
    pmi = torch.log((cooc * total + eps) / (row @ col + eps))
    ppmi = torch.clamp(pmi, min=0.0)
    if ppmi.numel() == 0:
        return torch.empty(0, embedding_dim)
    u, s, _ = torch.linalg.svd(ppmi)
    dim = min(embedding_dim, u.size(1))
    emb = u[:, :dim] * torch.sqrt(s[:dim]).unsqueeze(0)
    if dim < embedding_dim:
        emb = F.pad(emb, (0, embedding_dim - dim))
    return F.normalize(emb, dim=-1)


class SemanticEmbeddingRegularizer(nn.Module):
    """Training-time graph embedding regularization."""

    def __init__(self, graph_embeddings: torch.Tensor, trainable: bool = False) -> None:
        super().__init__()
        if trainable:
            self.embeddings = nn.Parameter(graph_embeddings.clone().float())
        else:
            self.register_buffer("embeddings", graph_embeddings.clone().float(), persistent=True)

    def target_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(token_ids, self.embeddings)

    def forward(
        self,
        predicted_embeddings: torch.Tensor,
        token_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = self.target_embeddings(token_ids).to(dtype=predicted_embeddings.dtype)
        cosine = F.cosine_similarity(predicted_embeddings, target, dim=-1)
        loss = 1.0 - cosine
        if mask is not None:
            loss = loss * mask.to(dtype=loss.dtype)
            return loss.sum() / mask.to(dtype=loss.dtype).sum().clamp_min(1.0)
        return loss.mean()

