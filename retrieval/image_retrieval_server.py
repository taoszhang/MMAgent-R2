#!/usr/bin/env python3
"""Standalone Visual Retrieval Server (EVA-CLIP-8B + FAISS) for MMAgent-R2.

Supports both visual KB metadata schemas out-of-the-box:
  1) 100K Wikipedia (`taoszhang/MMAgent-R2-Eval`, InfoSeek / MMHops): `[{"path": "wikipedia_images_full/...", "text": "..."}]`
  2) 2M WikiWeb2M (`retrieval/build_visual_index.py`, E-VQA): `[{"image_id": "...", "entity_name": "..."}]`
     (resolves image path to `<image_root>/candidate_images_jpg/<image_id>.jpg`)
"""

import argparse
import base64
import io
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Optional

import faiss
import numpy as np
import requests
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModel, CLIPImageProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_image_from_any(source: str) -> Optional[Image.Image]:
    """Load an RGB PIL image from a local file path, HTTP(S) URL, or base64 string."""
    try:
        clean = source[7:] if source.startswith("file://") else source
        if os.path.exists(clean):
            return Image.open(clean).convert("RGB")
        if clean.startswith(("http://", "https://")):
            resp = requests.get(clean, timeout=15)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        raw = base64.b64decode(clean)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        logger.warning(f"Failed to load image from {source[:120]!r}: {exc}")
        return None


class EvaClipImageEncoder:
    def __init__(self, model_path: str, use_fp16: bool = True, device: str = "cuda:0"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and self.device.type == "cuda"
        self.processor = CLIPImageProcessor(
            do_resize=True,
            size={"shortest_edge": 224},
            resample=3,
            do_center_crop=True,
            crop_size={"height": 224, "width": 224},
            do_rescale=True,
            rescale_factor=1 / 255,
            do_normalize=True,
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711],
            do_convert_rgb=True,
        )
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(self.device).eval()
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode(self, image_sources: list[str]) -> tuple[np.ndarray, list[str]]:
        imgs = []
        valid_sources = []
        for src in image_sources:
            img = load_image_from_any(src)
            if img is not None:
                imgs.append(img)
                valid_sources.append(src)
        if not imgs:
            return np.zeros((0, 0), dtype=np.float32), []

        with self._lock:
            pv = self.processor(images=imgs, return_tensors="pt").pixel_values.to(self.device)
            if self.use_fp16:
                pv = pv.half()
            feats = self.model.encode_image(pv)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.float().cpu().numpy().astype(np.float32, order="C"), valid_sources


class VisualFaissRetriever:
    def __init__(self, args: argparse.Namespace):
        logger.info(f"Loading visual FAISS index from {args.index_path} ...")
        self.index = faiss.read_index(args.index_path)
        if args.faiss_gpu and hasattr(faiss, "StandardGpuResources") and torch.cuda.is_available():
            logger.info("Moving visual FAISS index to GPU ...")
            res = faiss.StandardGpuResources()
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index, co)

        logger.info(f"Loading candidate metadata from {args.meta_path} ...")
        with open(args.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        logger.info(f"Loading EVA-CLIP encoder from {args.model_path} ...")
        self.encoder = EvaClipImageEncoder(model_path=args.model_path, use_fp16=args.use_fp16)
        self.image_root = args.image_root
        self._search_lock = threading.Lock()
        logger.info(f"Visual retrieval server ready (ntotal={self.index.ntotal}, meta={len(self.meta)}).")

    def _resolve_item(self, item: dict) -> tuple[str, str]:
        entity_text = (
            item.get("text")
            or item.get("entity_name")
            or ((item.get("page_titles") or [""])[0] if isinstance(item.get("page_titles"), list) else "")
        )
        cand_path = item.get("path") or item.get("local_path") or ""
        if not cand_path and item.get("image_id"):
            cand_path = os.path.join("candidate_images_jpg", f"{item['image_id']}.jpg")
        if self.image_root and cand_path and not os.path.isabs(cand_path):
            cand_path = os.path.join(self.image_root, cand_path)
        return cand_path, str(entity_text)

    def retrieve(self, image_inputs: list[str], topk: int = 15) -> list[dict]:
        query_emb, valid_sources = self.encoder.encode(image_inputs)
        if query_emb.size == 0:
            return []
        with self._search_lock:
            scores, idxs = self.index.search(query_emb, k=topk)

        out = []
        for q_idx, (src, retrieved) in enumerate(zip(valid_sources, idxs)):
            candidates = []
            for rank, doc_idx in enumerate(retrieved):
                if 0 <= int(doc_idx) < len(self.meta):
                    item = self.meta[int(doc_idx)]
                    cand_path, entity_text = self._resolve_item(item)
                    candidates.append(
                        {
                            "path": cand_path,
                            "text": entity_text,
                            "image_id": item.get("image_id", ""),
                            "score": float(scores[q_idx][rank]),
                        }
                    )
            out.append({"query": src, "retrieved": candidates})
        return out


class ImageQueryRequest(BaseModel):
    image_inputs: list[str]
    topk: int = 15


_visual_retriever: Optional[VisualFaissRetriever] = None


def create_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        global _visual_retriever
        _visual_retriever = VisualFaissRetriever(args)
        yield

    app = FastAPI(title="MMAgent-R2 Visual Retrieval Server (EVA-CLIP-8B)", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "ready": _visual_retriever is not None}

    @app.post("/retrieve")
    def retrieve_endpoint(req: ImageQueryRequest):
        if _visual_retriever is None:
            raise HTTPException(status_code=503, detail="Visual retriever is still initializing")
        results = _visual_retriever.retrieve(req.image_inputs, topk=req.topk)
        return {"result": results}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MMAgent-R2 Visual Retrieval Server (EVA-CLIP-8B + FAISS)")
    parser.add_argument("--index_path", type=str, required=True, help="Path to EVA-CLIP FAISS index")
    parser.add_argument("--meta_path", type=str, required=True, help="Path to candidate metadata JSON")
    parser.add_argument(
        "--model_path",
        type=str,
        default="BAAI/EVA-CLIP-8B",
        help="HuggingFace model ID or local directory for EVA-CLIP-8B",
    )
    parser.add_argument("--image_root", type=str, default="", help="Root directory containing extracted candidate images")
    parser.add_argument("--faiss_gpu", action="store_true", help="Move FAISS index to GPU")
    parser.add_argument("--use_fp16", action="store_true", default=True, help="Run EVA-CLIP-8B in FP16")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7000)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    uvicorn.run(create_app(cli_args), host=cli_args.host, port=cli_args.port)
