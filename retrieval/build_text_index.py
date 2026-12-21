#!/usr/bin/env python3
"""Build E5-base-v2 Dense Text FAISS Index (800-char Wikipedia chunks) over Public KBs.

Supports:
  1) Official Google Encyclopedic-VQA 2M KB (`encyclopedic_kb_wiki.json`)
  2) Standard 100K Wikipedia JSONL (`[{"title": "...", "text": "..."}]`)

Produces `multi_hop_wiki_contents.jsonl` and `e5_Flat.index` ready for `text_retrieval_server.py`.
"""

import argparse
import json
import os

import faiss
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def chunk_article(title: str, text: str, chunk_chars: int = 800) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return [f"{title}\n{title}"]
    chunks = []
    for start in range(0, len(clean), chunk_chars):
        piece = clean[start : start + chunk_chars]
        chunks.append(f"{title}\n{piece}")
    return chunks


def iter_articles(input_path: str, fmt: str):
    if fmt == "evqa_json":
        with open(input_path, "r", encoding="utf-8") as f:
            kb = json.load(f)
        for page in kb.values():
            title = str(page.get("title", "")).strip()
            sections = page.get("section_texts") or []
            full_text = "\n".join(str(s) for s in sections if s)
            if title:
                yield title, full_text
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                title = str(obj.get("title") or obj.get("wikipedia_title") or "").strip()
                text = str(obj.get("text") or obj.get("wikipedia_content") or obj.get("contents") or "")
                if title:
                    yield title, text


@torch.inference_mode()
def encode_passages(model, tokenizer, passages: list[str], device: torch.device, max_len: int = 256):
    prefixed = [f"passage: {p}" for p in passages]
    inp = tokenizer(prefixed, max_length=max_len, padding=True, truncation=True, return_tensors="pt")
    inp = {k: v.to(device) for k, v in inp.items()}
    out = model(**inp, return_dict=True)
    hidden = out.last_hidden_state.masked_fill(~inp["attention_mask"][..., None].bool(), 0.0)
    emb = hidden.sum(dim=1) / inp["attention_mask"].sum(dim=1)[..., None]
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.float().cpu().numpy().astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build E5-base-v2 800-char Chunk FAISS Index")
    parser.add_argument("--input_kb", required=True, help="Path to encyclopedic_kb_wiki.json or Wiki100K JSONL")
    parser.add_argument("--input_format", required=True, choices=["evqa_json", "wiki_jsonl"])
    parser.add_argument("--output_dir", required=True, help="Directory to write e5_Flat.index & corpus JSONL")
    parser.add_argument("--encoder_model", default="intfloat/e5-base-v2")
    parser.add_argument("--chunk_chars", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    corpus_out = os.path.join(args.output_dir, "multi_hop_wiki_contents.jsonl")
    index_out = os.path.join(args.output_dir, "e5_Flat.index")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_model, use_fast=True)
    model = AutoModel.from_pretrained(args.encoder_model).to(device).eval()
    if device.type == "cuda":
        model = model.half()

    index = None
    doc_id = 0
    buf: list[str] = []

    with open(corpus_out, "w", encoding="utf-8") as cf:
        for title, body in tqdm(iter_articles(args.input_kb, args.input_format), desc="Chunking & Encoding"):
            for chunk in chunk_article(title, body, args.chunk_chars):
                cf.write(json.dumps({"id": str(doc_id), "contents": chunk}, ensure_ascii=False) + "\n")
                doc_id += 1
                buf.append(chunk)
                if len(buf) >= args.batch_size:
                    emb = encode_passages(model, tokenizer, buf, device)
                    if index is None:
                        index = faiss.IndexFlatIP(emb.shape[1])
                    index.add(emb)
                    buf.clear()
        if buf:
            emb = encode_passages(model, tokenizer, buf, device)
            if index is None:
                index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb)
            buf.clear()

    if index is None:
        raise RuntimeError("No chunks encoded; check --input_kb.")
    faiss.write_index(index, index_out)
    print(f"Indexed {index.ntotal:,} chunks -> {index_out} and {corpus_out}")


if __name__ == "__main__":
    main()
