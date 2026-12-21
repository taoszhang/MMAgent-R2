#!/usr/bin/env python3
"""Build EVA-CLIP-8B Visual (+ Title Combined) FAISS Index over Official Public KBs.

Supports:
  1) InfoSeek / MMHops 100K Wikipedia KB JSONL (`[{"entity_id", "title", "image_path"}, ...]`)
  2) Encyclopedic-VQA ~2M KB (`encyclopedic_kb_wiki.json` + `TREC-AToMiC/AToMiC-Images-v0.2` parquets)

Follows Section 4.1.2 of MMAgent-R2: encodes Wikipedia entity images and titles with
`BAAI/EVA-CLIP-8B`, L2-normalizes each modality, and builds `IndexFlatIP` over the
L2-normalized sum `(img_emb + txt_emb) / ||img_emb + txt_emb||`.
"""

import argparse
import glob
import io
import json
import os
from urllib.parse import unquote, urlparse

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, CLIPImageProcessor, CLIPTokenizer


def build_clip_processor() -> CLIPImageProcessor:
    return CLIPImageProcessor(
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


@torch.inference_mode()
def encode_batch(
    model,
    processor: CLIPImageProcessor,
    tokenizer: CLIPTokenizer,
    images: list[Image.Image],
    titles: list[str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pv = processor(images=images, return_tensors="pt").pixel_values.to(device, dtype=torch.float16)
    tok = tokenizer(titles, padding=True, truncation=True, max_length=77, return_tensors="pt").input_ids.to(device)

    img_f = model.encode_image(pv).float()
    txt_f = model.encode_text(tok).float()
    img_f = torch.nn.functional.normalize(img_f, dim=-1)
    txt_f = torch.nn.functional.normalize(txt_f, dim=-1)
    comb_f = torch.nn.functional.normalize(img_f + txt_f, dim=-1)

    return (
        img_f.cpu().numpy().astype("float32"),
        txt_f.cpu().numpy().astype("float32"),
        comb_f.cpu().numpy().astype("float32"),
    )


def iter_wiki100k_entries(kb_jsonl: str, image_root: str):
    with open(kb_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            rel_path = item.get("image_path") or item.get("path")
            if not rel_path:
                continue
            full_path = rel_path if os.path.isabs(rel_path) else os.path.join(image_root, rel_path)
            if not os.path.exists(full_path):
                continue
            try:
                img = Image.open(full_path).convert("RGB")
            except Exception:
                continue
            title = str(item.get("title") or item.get("text") or "")
            yield img, title, {"entity_id": item.get("entity_id", ""), "path": rel_path, "text": title}


def iter_evqa_atomic_entries(kb_json: str, atomic_parquet_dir: str, save_thumb_dir: str = ""):
    import pandas as pd

    print(f"Indexing allowed image URLs from official E-VQA KB: {kb_json} ...")
    with open(kb_json, "r", encoding="utf-8") as f:
        kb = json.load(f)

    filename_to_title: dict[str, str] = {}
    for page_url, page in kb.items():
        title = page.get("title", "")
        for u in page.get("image_urls", []):
            fname = unquote(os.path.basename(urlparse(u).path))
            if fname:
                filename_to_title[fname] = title
    del kb
    print(f"Collected {len(filename_to_title):,} KB-linked image filenames.")

    if save_thumb_dir:
        os.makedirs(save_thumb_dir, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(atomic_parquet_dir, "*.parquet")))
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        for _, row in df.iterrows():
            img_url = str(row.get("image_url", ""))
            fname = unquote(os.path.basename(urlparse(img_url).path))
            if fname not in filename_to_title:
                continue
            img_id = str(row.get("image_id", ""))
            raw_img = row.get("image")
            img_bytes = raw_img.get("bytes") if isinstance(raw_img, dict) else raw_img
            if not img_bytes:
                continue
            try:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue
            if save_thumb_dir and img_id:
                thumb_path = os.path.join(save_thumb_dir, f"{img_id}.jpg")
                if not os.path.exists(thumb_path):
                    img.save(thumb_path, format="JPEG", quality=90)
            title = filename_to_title[fname]
            yield img, title, {"image_id": img_id, "image_url": img_url, "entity_name": title}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EVA-CLIP-8B Visual+Title FAISS Index")
    parser.add_argument("--mode", required=True, choices=["wiki100k", "evqa_atomic"])
    parser.add_argument("--model_path", default="BAAI/EVA-CLIP-8B", help="EVA-CLIP-8B HF ID or local dir")
    parser.add_argument("--output_dir", required=True, help="Output directory for FAISS indices & metadata.json")
    parser.add_argument("--batch_size", type=int, default=128)

    # Wiki100K args
    parser.add_argument("--kb_jsonl", default="", help="100K Wikipedia image+title JSONL")
    parser.add_argument("--image_root", default="", help="Root directory of extracted Wikipedia images")

    # E-VQA (Google Encyclopedic-VQA + TREC-AToMiC/AToMiC-Images-v0.2) args
    parser.add_argument("--evqa_kb_json", default="", help="Path to official encyclopedic_kb_wiki.json")
    parser.add_argument("--atomic_parquet_dir", default="", help="Path to TREC-AToMiC/AToMiC-Images-v0.2/data")
    parser.add_argument("--save_thumb_dir", default="", help="Optional dir to dump candidate_images_jpg/<id>.jpg")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    processor = build_clip_processor()
    tokenizer = CLIPTokenizer.from_pretrained(args.model_path)
    model = AutoModel.from_pretrained(args.model_path, torch_dtype=torch.float16, trust_remote_code=True)
    model = model.to(device).eval()

    stream = (
        iter_wiki100k_entries(args.kb_jsonl, args.image_root)
        if args.mode == "wiki100k"
        else iter_evqa_atomic_entries(args.evqa_kb_json, args.atomic_parquet_dir, args.save_thumb_dir)
    )

    img_index = None
    comb_index = None
    metadata: list[dict] = []
    buf_imgs, buf_titles, buf_meta = [], [], []

    def _flush():
        nonlocal img_index, comb_index
        img_e, _, comb_e = encode_batch(model, processor, tokenizer, buf_imgs, buf_titles, device)
        if img_index is None:
            dim = img_e.shape[1]
            img_index = faiss.IndexFlatIP(dim)
            comb_index = faiss.IndexFlatIP(dim)
        img_index.add(img_e)
        comb_index.add(comb_e)
        metadata.extend(buf_meta)
        buf_imgs.clear()
        buf_titles.clear()
        buf_meta.clear()

    for img, title, meta in tqdm(stream, desc=f"Encoding [{args.mode}]"):
        buf_imgs.append(img)
        buf_titles.append(title)
        buf_meta.append(meta)
        if len(buf_imgs) >= args.batch_size:
            _flush()
    if buf_imgs:
        _flush()

    if comb_index is None:
        raise RuntimeError("No valid images were indexed; check input paths.")

    faiss.write_index(comb_index, os.path.join(args.output_dir, "combined.index"))
    faiss.write_index(img_index, os.path.join(args.output_dir, "image.index"))
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Saved {comb_index.ntotal:,} vectors and metadata.json to {args.output_dir}")


if __name__ == "__main__":
    main()
