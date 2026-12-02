"""CogStream's encoder setup and retriever factory."""

from typing import Sequence

import torch

from .dense import DenseRetriever


BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEncoder:
    def __init__(self, device: str | torch.device):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested for QA encoding but PyTorch cannot use it")
        self.tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL, revision=BGE_REVISION)
        self.model = AutoModel.from_pretrained(
            BGE_MODEL, revision=BGE_REVISION, torch_dtype=torch.float32
        ).to(self.device).eval()

    @torch.inference_mode()
    def _encode(self, texts: Sequence[str]) -> torch.Tensor:
        embeddings = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(
                list(texts[start:start + batch_size]), padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            ).to(self.device)
            embeddings.append(self.model(**tokens).last_hidden_state[:, 0].cpu())
        return torch.cat(embeddings)

    def encode_queries(self, texts: Sequence[str]) -> torch.Tensor:
        return self._encode([BGE_QUERY_PREFIX + text for text in texts])

    def encode_documents(self, qa_pairs: Sequence[tuple[str, str]]) -> torch.Tensor:
        return self._encode([f"Q: {question}\nA: {answer}" for question, answer in qa_pairs])


RETRIEVERS = {"dense": DenseRetriever}


def make_retriever(name, encoder):
    return RETRIEVERS[name](encoder)
