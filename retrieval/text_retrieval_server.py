#!/usr/bin/env python3
"""Standalone Dense Text Retrieval Server (E5 / BGE + FAISS) for MMAgent-R2.

Exposes a FastAPI POST `/retrieve` endpoint compatible with MMAgent-R2's `text_search` tool:
    POST /retrieve
    {"queries": ["..."], "topk": 3, "return_scores": false}
"""

import argparse
import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional

import datasets
import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method: str = "mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise NotImplementedError(f"Unsupported pooling method: {pooling_method}")


class DenseTextEncoder:
    def __init__(
        self,
        retriever_name: str,
        model_path: str,
        pooling_method: str = "mean",
        max_length: int = 256,
        use_fp16: bool = True,
        device: str = "cuda:0",
    ):
        self.retriever_name = retriever_name.lower()
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(self.device).eval()
        if use_fp16 and self.device.type == "cuda":
            self.model = self.model.half()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode(self, query_list: list[str]) -> np.ndarray:
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.retriever_name:
            formatted = [f"query: {q}" for q in query_list]
        elif "bge" in self.retriever_name:
            formatted = [f"Represent this sentence for searching relevant passages: {q}" for q in query_list]
        else:
            formatted = list(query_list)

        with self._lock:
            inputs = self.tokenizer(
                formatted,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs, return_dict=True)
            emb = pooling(
                getattr(outputs, "pooler_output", None),
                outputs.last_hidden_state,
                inputs["attention_mask"],
                self.pooling_method,
            )
            if "dpr" not in self.retriever_name:
                emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb.detach().cpu().numpy().astype(np.float32, order="C")


class DenseFaissRetriever:
    def __init__(self, args: argparse.Namespace):
        logger.info(f"Loading FAISS index from {args.index_path} ...")
        self.index = faiss.read_index(args.index_path)

        if args.faiss_gpu and hasattr(faiss, "index_cpu_to_all_gpus") and torch.cuda.is_available():
            logger.info("Moving FAISS index to visible GPU(s) (fp16 sharded) ...")
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)

        logger.info(f"Loading JSONL corpus from {args.corpus_path} ...")
        self.corpus = datasets.load_dataset("json", data_files=args.corpus_path, split="train", num_proc=4)

        logger.info(f"Loading text encoder [{args.retriever_name}] from {args.retriever_model} ...")
        self.encoder = DenseTextEncoder(
            retriever_name=args.retriever_name,
            model_path=args.retriever_model,
            pooling_method=args.pooling_method,
            max_length=args.query_max_length,
            use_fp16=args.use_fp16,
        )
        self.topk = args.topk
        self.batch_size = args.batch_size
        self._search_lock = threading.Lock()
        logger.info(f"Text retrieval server ready (ntotal={self.index.ntotal}, default topk={self.topk}).")

    def batch_search(self, queries: list[str], topk: Optional[int] = None, return_scores: bool = False):
        k = topk or self.topk
        all_docs = []
        all_scores = []

        for start in range(0, len(queries), self.batch_size):
            batch_q = queries[start : start + self.batch_size]
            emb = self.encoder.encode(batch_q)
            with self._search_lock:
                scores, idxs = self.index.search(emb, k=k)
            for row_scores, row_idxs in zip(scores.tolist(), idxs.tolist()):
                docs = [self.corpus[int(i)] for i in row_idxs if 0 <= int(i) < len(self.corpus)]
                all_docs.append(docs)
                all_scores.append(row_scores[: len(docs)])

        if return_scores:
            return all_docs, all_scores
        return all_docs


class QueryRequest(BaseModel):
    queries: list[str]
    topk: Optional[int] = None
    return_scores: bool = False


_retriever: Optional[DenseFaissRetriever] = None


def create_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        global _retriever
        _retriever = DenseFaissRetriever(args)
        yield

    app = FastAPI(title="MMAgent-R2 Dense Text Retrieval Server", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "ready": _retriever is not None}

    @app.post("/retrieve")
    def retrieve(req: QueryRequest):
        if _retriever is None:
            raise HTTPException(status_code=503, detail="Retriever is still initializing")
        if not req.queries:
            return {"result": []}
        out = _retriever.batch_search(req.queries, topk=req.topk, return_scores=req.return_scores)
        if req.return_scores:
            docs, scores = out
            combined = [
                [{"document": d, "score": s} for d, s in zip(doc_list, score_list)]
                for doc_list, score_list in zip(docs, scores)
            ]
            return {"result": combined}
        return {"result": out}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MMAgent-R2 Dense Text Retrieval Server")
    parser.add_argument("--index_path", type=str, required=True, help="Path to FAISS e5_Flat.index")
    parser.add_argument("--corpus_path", type=str, required=True, help="Path to Wikipedia corpus JSONL")
    parser.add_argument("--retriever_name", type=str, default="e5", help="Retriever type (e5 / bge / dpr)")
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="intfloat/e5-base-v2",
        help="HuggingFace model ID or local directory for text encoder",
    )
    parser.add_argument("--pooling_method", type=str, default="mean", choices=["mean", "cls", "pooler"])
    parser.add_argument("--query_max_length", type=int, default=256)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--faiss_gpu", action="store_true", help="Move FAISS index onto visible GPU(s)")
    parser.add_argument("--use_fp16", action="store_true", default=True, help="Run encoder in FP16 on GPU")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    uvicorn.run(create_app(cli_args), host=cli_args.host, port=cli_args.port)
