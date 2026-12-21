#!/usr/bin/env python3
"""Run MMAgent-R2 on a complete dataset or a user-supplied image question.

Dataset inference processes every record in input order, using pre-retrieved
image candidates or a live visual retrieval service. Both vLLM and Transformers
support InfoSeek, Encyclopedic-VQA and MMHops.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
from typing import Any, Optional

import requests
import torch
import yaml
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, StoppingCriteria, StoppingCriteriaList

try:
    from qwen_vl_utils import process_vision_info as _qwen_process_vision_info
except ImportError:
    _qwen_process_vision_info = None

STOP_STRINGS = ["</rerank>", "</answer>", "</search_call>"]

DEFAULT_SYSTEM_CONTENT = "You are a helpful and harmless assistant."

SINGLE_IMAGE_USER_PREFIX_TEMPLATE = (
    "You will be given 1 query image. Answer the given question. "
    "You must conduct reasoning inside <reason> and </reason> first every time you get new information, "
    "and on EVERY turn you must start your reply with a <reason>...</reason> block "
    "before producing any other tag or content. "
    "On the FIRST turn, you MUST call the image_search tool to retrieve candidate images by: "
    '<search_call>{{"name": "image_search", "arguments": {{}}}}</search_call>. '
    "After receiving candidate images, carefully compare the query image with each candidate. "
    "If you find a candidate whose entity matches the query image, output <rerank>ENTITY_NAME</rerank> to select it. "
    "If NONE of the candidates in the current batch correspond to the query image, "
    "output <rerank>{reject_token}</rerank> to reject the entire batch and retrieve more candidates. "
    "After successful reranking (when you output an entity name), you may call text_search for additional information: "
    '<search_call>{{"name": "text_search", "arguments": {{"query_list": ["your query"]}}}}</search_call>. '
    "When you are ready to respond, output your final answer inside <answer>...</answer>{answer_hint}. "
    "For example, <answer>Beijing</answer>. Question: "
)

MMHOPS_USER_PREFIX_TEMPLATE = (
    "You will be given one or more query images. Answer the given question. "
    "You must conduct reasoning inside <reason> and </reason> first every time you get new information, "
    "and on EVERY turn you must start your reply with a <reason>...</reason> block "
    "before producing any other tag or content. "
    "For EACH query image, you MUST call the image_search tool with the corresponding image_index "
    "to retrieve candidate images. For example, for the first query image: "
    '<search_call>{{"name": "image_search", "arguments": {{"image_index": 1}}}}</search_call>, '
    "for the second query image: "
    '<search_call>{{"name": "image_search", "arguments": {{"image_index": 2}}}}</search_call>, and so on. '
    "After receiving candidate images for a given query image, carefully compare that query image with each candidate. "
    "If you find a candidate whose entity matches the query image, output <rerank>ENTITY_NAME</rerank> to select it. "
    "If NONE of the candidates in the current batch correspond to the query image, "
    "output <rerank>{reject_token}</rerank> to reject the entire batch and retrieve more candidates. "
    "You must complete the image_search and rerank process for each query image before moving on to the next. "
    "After successful reranking for all query images, you may call text_search for additional information: "
    '<search_call>{{"name": "text_search", "arguments": {{"query_list": ["your query"]}}}}</search_call>. '
    "When you are ready to respond, output your final answer inside <answer>...</answer> (a single word or phrase). "
    "For example, <answer>Beijing</answer>. Question: "
)

SEARCH_CALL_RE = re.compile(r"<search_call>\s*(.*?)\s*</search_call>", re.DOTALL)
RERANK_RE = re.compile(r"<rerank>\s*(.*?)\s*</rerank>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

TASK_DEFAULTS = {
    "infoseek": {"max_turns": 7, "max_model_len": 20000, "max_response_length": 12000},
    "evqa": {"max_turns": 8, "max_model_len": 20000, "max_response_length": 12000},
    "mmhops": {"max_turns": 10, "max_model_len": 25000, "max_response_length": 16000},
}


class FastStopTagCriteria(StoppingCriteria):
    """Stop generation when a tool call, rerank decision or final answer ends."""

    def __init__(self, tokenizer, stop_strings: list[str], tail_tokens: int = 8):
        super().__init__()
        self.tokenizer = tokenizer
        self.stop_strings = tuple(stop_strings)
        self.tail_tokens = tail_tokens
        self.start_len = 0

    def set_start_len(self, start_len: int) -> None:
        self.start_len = start_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        done = []
        for row in input_ids:
            gen_len = row.shape[0] - self.start_len
            if gen_len <= 0:
                done.append(False)
                continue
            window = min(gen_len, self.tail_tokens)
            tail_text = self.tokenizer.decode(row[-window:], skip_special_tokens=False)
            done.append(any(s in tail_text for s in self.stop_strings))
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def build_user_prefix(task: str, reject_token: str = "False") -> str:
    if task == "mmhops":
        return MMHOPS_USER_PREFIX_TEMPLATE.format(reject_token=reject_token)
    answer_hint = " (a single word or phrase)" if task == "infoseek" else ""
    return SINGLE_IMAGE_USER_PREFIX_TEMPLATE.format(reject_token=reject_token, answer_hint=answer_hint)


def remap_path(path: str, path_remaps: list[tuple[str, str]]) -> str:
    if not isinstance(path, str):
        return path
    clean = path[7:] if path.startswith("file://") else path
    for old_prefix, new_prefix in path_remaps:
        if clean.startswith(old_prefix):
            clean = new_prefix + clean[len(old_prefix) :]
            break
    return clean


def load_resized_image(
    image_path: str,
    max_pixels: Optional[int] = None,
    min_pixels: Optional[int] = None,
) -> Optional[Image.Image]:
    if not isinstance(image_path, str):
        return None
    clean = image_path[7:] if image_path.startswith("file://") else image_path
    if not os.path.exists(clean):
        return None
    try:
        img = Image.open(clean).convert("RGB")
    except Exception:
        return None

    w, h = img.size
    pixels = w * h
    if max_pixels is not None and pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        w, h = img.size
        pixels = w * h
    if min_pixels is not None and pixels < min_pixels:
        scale = math.sqrt(min_pixels / pixels)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def stage_images_to_local(
    samples: list[dict],
    cache_dir: str,
    path_remaps: list[tuple[str, str]],
    candidate_tar_path: str = "",
    candidate_lmdb_path: str = "",
) -> tuple[int, int]:
    """Optionally stage query and candidate images into a fast local directory (e.g. /tmp)."""
    os.makedirs(cache_dir, exist_ok=True)
    copied = 0
    missing = 0

    lmdb_env = None
    if candidate_lmdb_path and os.path.exists(candidate_lmdb_path):
        try:
            import lmdb

            lmdb_env = lmdb.open(candidate_lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        except Exception:
            lmdb_env = None

    pending_tar: dict[str, str] = {}

    def _stage_one(raw_path: str) -> str:
        nonlocal copied, missing
        clean = remap_path(raw_path, path_remaps)
        ext = os.path.splitext(clean)[1] or ".jpg"
        dst = os.path.join(cache_dir, hashlib.md5(clean.encode("utf-8")).hexdigest() + ext)
        if os.path.exists(dst):
            return dst
        if os.path.exists(clean):
            shutil.copyfile(clean, dst)
            copied += 1
            return dst
        fname = os.path.basename(clean)
        base_id = os.path.splitext(fname)[0]
        if lmdb_env is not None:
            with lmdb_env.begin(buffers=True) as txn:
                blob = txn.get(base_id.encode("utf-8"))
                if blob is not None:
                    with open(dst, "wb") as out_f:
                        out_f.write(bytes(blob))
                    copied += 1
                    return dst
        if candidate_tar_path and os.path.exists(candidate_tar_path):
            pending_tar[fname] = dst
            return dst
        missing += 1
        return clean

    for row in samples:
        imgs = row.get("images", [])
        if imgs:
            row.setdefault("_orig_images", list(imgs))
            row["images"] = [_stage_one(p) for p in imgs]
        extra = row.get("extra_info") or {}
        ir = extra.get("image_retrieved", [])
        if ir and isinstance(ir[0], list):
            for group in ir:
                for item in group:
                    if isinstance(item, dict) and "path" in item:
                        item["path"] = _stage_one(item["path"])
        else:
            for item in ir:
                if isinstance(item, dict) and "path" in item:
                    item["path"] = _stage_one(item["path"])

    if pending_tar:
        import tarfile

        needed = set(pending_tar.keys())
        with tarfile.open(candidate_tar_path, "r") as tf:
            for member in tf:
                bname = os.path.basename(member.name)
                if bname in needed and member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        with open(pending_tar[bname], "wb") as out_f:
                            shutil.copyfileobj(fobj, out_f)
                        copied += 1
                        needed.remove(bname)
                        if not needed:
                            break
        missing += len(needed)

    if lmdb_env is not None:
        lmdb_env.close()
    return copied, missing


def initialize_chat_affixes(tokenizer) -> tuple[list[int], list[int]]:
    sys_ids = tokenizer.apply_chat_template([{}], add_generation_prompt=False, tokenize=True)
    if isinstance(sys_ids[0], list):
        sys_ids = sys_ids[0]
    full_ids = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=True)
    no_gen_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}], add_generation_prompt=False, tokenize=True
    )
    if isinstance(full_ids[0], list):
        full_ids = full_ids[0]
    if isinstance(no_gen_ids[0], list):
        no_gen_ids = no_gen_ids[0]
    assistant_prefix_ids = full_ids[len(no_gen_ids) :]
    return list(sys_ids), list(assistant_prefix_ids)


def extract_question_text(row: dict) -> str:
    raw_prompt = row.get("prompt", [])
    if isinstance(raw_prompt, str):
        merged = raw_prompt
    elif isinstance(raw_prompt, list):
        parts = [str(m.get("content", "") if isinstance(m, dict) else m) for m in raw_prompt]
        merged = "\n\n".join(p for p in parts if p)
    else:
        merged = str(raw_prompt)
    return re.sub(r"^(?:<image>\s*)+", "", merged).strip()


def build_initial_messages(
    row: dict,
    task: str,
    user_prefix: str,
    path_remaps: list[tuple[str, str]],
) -> tuple[list[dict], list[str]]:
    raw_prompt = row.get("prompt", [])
    if isinstance(raw_prompt, str):
        merged_content = raw_prompt
    elif isinstance(raw_prompt, list):
        parts = [str(m.get("content", "") if isinstance(m, dict) else m) for m in raw_prompt]
        merged_content = "\n\n".join(p for p in parts if p)
    else:
        merged_content = str(raw_prompt)

    all_raw_imgs = [remap_path(p, path_remaps) for p in (row.get("images") or [])]
    query_img_paths = all_raw_imgs if task == "mmhops" else (all_raw_imgs[:1] if all_raw_imgs else [])

    # Ensure `<image>` placeholders exist for query images if user provided plain question text
    if query_img_paths and "<image>" not in merged_content:
        merged_content = "".join("<image>\n" for _ in query_img_paths) + merged_content

    full_user = user_prefix + merged_content
    segments = [s for s in re.split(r"(<image>|<video>)", full_user) if s != ""]
    content_list = []
    img_offset = 0
    for seg in segments:
        if seg == "<image>" and img_offset < len(query_img_paths):
            q_path = query_img_paths[img_offset]
            img_offset += 1
            if os.path.exists(q_path):
                content_list.append({"type": "image", "image": Image.open(q_path).convert("RGB")})
            else:
                content_list.append({"type": "text", "text": "<image>"})
        else:
            content_list.append({"type": "text", "text": seg})

    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_CONTENT},
        {"role": "user", "content": content_list},
    ]
    return messages, query_img_paths


def extract_tool_calls(text: str) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    if "<search_call>" in text and "</search_call>" in text:
        for match in SEARCH_CALL_RE.findall(text):
            try:
                fc = json.loads(match)
                name = fc.get("name", "")
                args = fc.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if name:
                    calls.append((name, args if isinstance(args, dict) else {}))
            except Exception:
                pass
    if "<rerank>" in text and "</rerank>" in text:
        for match in RERANK_RE.findall(text):
            calls.append(("rerank", {"entity": match.strip()}))
    return calls


def call_text_search(
    session: requests.Session,
    url: str,
    query_list: list[str],
    topk: int = 3,
    timeout: int = 30,
) -> str:
    if not url:
        return json.dumps({"result": "Error: --text_retrieval_url is not configured."}, ensure_ascii=False)
    payload = {"queries": query_list, "topk": topk, "return_scores": False}
    try:
        resp = session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        res_list = resp.json().get("result", [])
    except Exception as exc:
        return json.dumps({"result": f"Search error: {exc}"}, ensure_ascii=False)

    pretty = []
    for per_query in res_list:
        buf = ""
        for idx, doc in enumerate(per_query):
            content = doc.get("document", doc).get("contents", "")
            lines = content.split("\n")
            title = lines[0] if lines else ""
            body = "\n".join(lines[1:]) if len(lines) > 1 else ""
            buf += f"Doc {idx + 1}(Title: {title}) {body}\n"
        pretty.append(buf)
    return json.dumps({"result": "\n---\n".join(pretty)}, ensure_ascii=False)


def call_live_image_retrieval(
    session: requests.Session,
    url: str,
    query_img_path: str,
    topk: int = 15,
    timeout: int = 30,
) -> list[dict]:
    """Query the live EVA-CLIP-8B visual retrieval server for top-K candidate images."""
    if os.path.exists(query_img_path):
        # Send local path if server is on the same host, or base64 if remote
        is_local = any(h in url for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if is_local:
            img_input = os.path.abspath(query_img_path)
        else:
            with open(query_img_path, "rb") as f:
                img_input = base64.b64encode(f.read()).decode("utf-8")
    else:
        img_input = query_img_path

    resp = session.post(url, json={"image_inputs": [img_input], "topk": topk}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json().get("result", [])
    if data and isinstance(data[0], dict):
        return data[0].get("retrieved", [])
    return []


def truncate_tool_text(text: str, max_len: int = 3000) -> str:
    return text[:max_len] if len(text) > max_len else text


def init_question_state(row: dict, task: str, num_query_images: int, path_remaps: list[tuple[str, str]]) -> dict:
    raw_ir = (row.get("extra_info") or {}).get("image_retrieved", [])
    if task == "mmhops":
        if raw_ir and isinstance(raw_ir[0], list):
            nested = [
                [{**item, "path": remap_path(item["path"], path_remaps)} for item in grp]
                for grp in raw_ir
            ]
        elif raw_ir:
            nested = [[{**item, "path": remap_path(item["path"], path_remaps)} for item in raw_ir]]
        else:
            nested = [[] for _ in range(max(1, num_query_images))]
    else:
        flat = [{**item, "path": remap_path(item["path"], path_remaps)} for item in raw_ir] if raw_ir else []
        nested = [flat]

    return {
        "candidates_per_image": nested,
        "current_image_index": 1,
        "search_offsets": {},
        "rerank_offsets": {},
        "rejection_counts": {},
        "selected_entities": {},
        "total_rejections": 0,
        "image_search_calls": 0,
        "rerank_calls": 0,
        "text_search_calls": 0,
    }


def execute_tools_step(
    tool_calls: list[tuple[str, dict]],
    task: str,
    query_img_paths: list[str],
    state: dict[str, Any],
    batch_size: int,
    max_rejections: int,
    image_max_pixels: int,
    image_min_pixels: int,
    text_topk: int,
    http_session: requests.Session,
    text_retrieval_url: str,
    image_retrieval_url: str,
    force_live_image_retrieval: bool,
) -> tuple[list[dict], list[Image.Image]]:
    """Execute one turn and return the tool messages and any retrieved images."""
    add_messages: list[dict] = []
    new_images: list[Image.Image] = []
    is_multi = task == "mmhops"

    for tool_name, tool_args in tool_calls:
        if tool_name == "image_search":
            state["image_search_calls"] += 1
            img_idx = int(tool_args.get("image_index", 1)) if is_multi else 1
            zero_idx = img_idx - 1

            # Ensure slots exist
            while len(state["candidates_per_image"]) <= max(0, zero_idx):
                state["candidates_per_image"].append([])

            if zero_idx < 0 or (query_img_paths and zero_idx >= max(len(query_img_paths), len(state["candidates_per_image"]))):
                add_messages.append(
                    {"role": "tool", "content": f"Error: image_index {img_idx} out of range."}
                )
                continue

            # Live visual retrieval if requested or if pre-retrieved candidate list is empty
            need_live = image_retrieval_url and (
                force_live_image_retrieval or not state["candidates_per_image"][zero_idx]
            )
            if need_live and zero_idx < len(query_img_paths) and state["search_offsets"].get(img_idx, 0) == 0:
                state["candidates_per_image"][zero_idx] = call_live_image_retrieval(
                    session=http_session,
                    url=image_retrieval_url,
                    query_img_path=query_img_paths[zero_idx],
                    topk=batch_size * (max(0, max_rejections) + 1),
                )

            candidates = state["candidates_per_image"][zero_idx]
            if not candidates:
                resp_text = "Error: No image_retrieved data available"
                resp_imgs = []
            else:
                off = state["search_offsets"].get(img_idx, 0)
                batch = candidates[off : off + batch_size]
                if not batch:
                    prefix = f" for query image {img_idx}" if is_multi else ""
                    resp_text = (
                        f"No more candidate images available{prefix}. "
                        "Please select the best matching entity from the previously shown candidates for reranking."
                    )
                    resp_imgs = []
                else:
                    loaded = []
                    header = (
                        f"Candidate images for query image {img_idx}:"
                        if is_multi
                        else "Candidate images and entity names:"
                    )
                    lines = [header]
                    for item in batch:
                        img = load_resized_image(item["path"], image_max_pixels, image_min_pixels)
                        if img is not None:
                            loaded.append(img)
                            lines.append(f"<image> Entity: {item['text']}")
                        else:
                            lines.append(f"Entity: {item['text']}")
                    resp_text = "\n".join(lines)
                    resp_imgs = loaded
                    new_off = off + batch_size
                    state["search_offsets"][img_idx] = new_off
                    state["rerank_offsets"][img_idx] = new_off
                    state["current_image_index"] = img_idx

            resp_text = truncate_tool_text(resp_text)
            if resp_imgs:
                content = []
                for seg in re.split(r"(<image>)", resp_text):
                    if seg == "<image>":
                        content.append({"type": "image"})
                    elif seg.strip():
                        content.append({"type": "text", "text": seg})
                add_messages.append({"role": "tool", "content": content})
                new_images.extend(resp_imgs)
            else:
                add_messages.append({"role": "tool", "content": resp_text})

        elif tool_name == "rerank":
            state["rerank_calls"] += 1
            entity = str(tool_args.get("entity", "")).strip()
            img_idx = state["current_image_index"]
            zero_idx = img_idx - 1
            is_reject = entity.lower() in ("false", "reject")

            if is_reject:
                rej_cnt = state["rejection_counts"].get(img_idx, 0)
                prefix = f" for query image {img_idx}" if is_multi else ""
                if max_rejections >= 0 and rej_cnt >= max_rejections:
                    resp_text = (
                        f"No more candidate images available{prefix}. "
                        "Please select the best matching entity from the previously shown candidates for reranking."
                    )
                    add_messages.append({"role": "tool", "content": resp_text})
                else:
                    candidates = (
                        state["candidates_per_image"][zero_idx]
                        if 0 <= zero_idx < len(state["candidates_per_image"])
                        else []
                    )
                    off = state["rerank_offsets"].get(img_idx, batch_size)
                    batch = candidates[off : off + batch_size]
                    if not batch:
                        resp_text = (
                            f"No more candidate images available{prefix}. "
                            "Please select the best matching entity from the previously shown candidates for reranking."
                        )
                        add_messages.append({"role": "tool", "content": resp_text})
                    else:
                        loaded = []
                        header = (
                            f"Candidate images for query image {img_idx}:"
                            if is_multi
                            else "Candidate images and entity names:"
                        )
                        lines = [header]
                        for item in batch:
                            img = load_resized_image(item["path"], image_max_pixels, image_min_pixels)
                            if img is not None:
                                loaded.append(img)
                                lines.append(f"<image> Entity: {item['text']}")
                            else:
                                lines.append(f"Entity: {item['text']}")
                        resp_text = truncate_tool_text("\n".join(lines))
                        state["rerank_offsets"][img_idx] = off + batch_size
                        state["rejection_counts"][img_idx] = rej_cnt + 1
                        state["total_rejections"] += 1
                        if loaded:
                            content = []
                            for seg in re.split(r"(<image>)", resp_text):
                                if seg == "<image>":
                                    content.append({"type": "image"})
                                elif seg.strip():
                                    content.append({"type": "text", "text": seg})
                            add_messages.append({"role": "tool", "content": content})
                            new_images.extend(loaded)
                        else:
                            add_messages.append({"role": "tool", "content": resp_text})
            else:
                state["selected_entities"][img_idx] = entity

        elif tool_name == "text_search":
            qlist = tool_args.get("query_list", [])
            if isinstance(qlist, str):
                qlist = [qlist]
            if isinstance(qlist, list) and qlist:
                resp_text = call_text_search(
                    http_session, text_retrieval_url, [str(q) for q in qlist], topk=text_topk
                )
                state["text_search_calls"] += 1
                add_messages.append({"role": "tool", "content": truncate_tool_text(resp_text)})

    return add_messages, new_images


def check_entity_hit(task: str, selected_entities: dict[int, str], gt_info: dict) -> bool:
    def _norm(s: str) -> str:
        return s.lower().strip().replace("_", " ").replace("-", " ")

    if task == "mmhops":
        gt_entities = gt_info.get("entities") or []
        if not gt_entities:
            return False
        chosen = {_norm(v) for v in selected_entities.values() if v}
        return all(_norm(ge) in chosen for ge in gt_entities if ge)

    gt_entity = gt_info.get("entity", "")
    sel = selected_entities.get(1, "")
    return bool(sel and gt_entity and _norm(sel) == _norm(gt_entity))


def run_single_sample(
    row: dict,
    sample_idx: int,
    task: str,
    backend: str,
    user_prefix: str,
    processor,
    tool_schemas: list[dict],
    system_prompt_ids: list[int],
    assistant_prefix_ids: list[int],
    http_session: requests.Session,
    text_retrieval_url: str,
    image_retrieval_url: str,
    force_live_image_retrieval: bool,
    path_remaps: list[tuple[str, str]],
    batch_size: int,
    max_rejections: int,
    image_max_pixels: int,
    image_min_pixels: int,
    text_topk: int,
    max_turns: int,
    max_new_tokens: int,
    max_response_length: int,
    llm=None,
    sampling_params=None,
    hf_model=None,
    fast_stop: Optional[FastStopTagCriteria] = None,
    stopping_criteria_list: Optional[StoppingCriteriaList] = None,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    messages, query_img_paths = build_initial_messages(row, task, user_prefix, path_remaps)
    if _qwen_process_vision_info is not None:
        q_images, _ = _qwen_process_vision_info(
            messages,
            image_patch_size=processor.image_processor.patch_size,
            return_video_metadata=True,
        )
    else:
        q_images = [
            part["image"]
            for msg in messages
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if isinstance(part, dict) and part.get("type") == "image" and isinstance(part.get("image"), Image.Image)
        ]
    raw_prompt = processor.apply_chat_template(
        messages,
        tools=tool_schemas,
        add_generation_prompt=True,
        tokenize=False,
    )
    state = init_question_state(row, task, len(query_img_paths), path_remaps)

    if backend == "vllm":
        from vllm.inputs import TokensPrompt

        all_images: list[Image.Image] = list(q_images) if q_images else []
        prompt_ids: list[int] = processor.tokenizer.encode(raw_prompt, add_special_tokens=False)
        init_prompt_len = len(prompt_ids)
    else:
        init_inputs = processor(text=[raw_prompt], images=q_images if q_images else None, return_tensors="pt")
        cur_input_ids = init_inputs["input_ids"].to(device)
        cur_pixel_values = (
            init_inputs["pixel_values"].to(device, dtype=hf_model.dtype)
            if "pixel_values" in init_inputs and init_inputs["pixel_values"] is not None
            else None
        )
        cur_grid_thw = (
            init_inputs["image_grid_thw"].to(device)
            if "image_grid_thw" in init_inputs and init_inputs["image_grid_thw"] is not None
            else None
        )
        init_prompt_len = int(cur_input_ids.shape[1])
        assistant_prefix_tensor = torch.tensor([assistant_prefix_ids], dtype=torch.long, device=device)

    turns = 0
    transcript_parts: list[str] = []

    while turns < max_turns:
        if backend == "vllm":
            mm_data = {"image": list(all_images)} if all_images else {}
            vllm_prompt = TokensPrompt(prompt_token_ids=list(prompt_ids), multi_modal_data=mm_data)
            outputs = llm.generate([vllm_prompt], sampling_params=sampling_params, use_tqdm=False)

            new_ids = list(outputs[0].outputs[0].token_ids)
            prompt_ids.extend(new_ids)
            turns += 1
            turn_text = processor.tokenizer.decode(new_ids, skip_special_tokens=False)
            cur_resp_len = len(prompt_ids) - init_prompt_len
        else:
            fast_stop.set_start_len(cur_input_ids.shape[1])
            gen_kwargs = {
                "input_ids": cur_input_ids,
                "attention_mask": torch.ones_like(cur_input_ids),
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
                "stopping_criteria": stopping_criteria_list,
                "pad_token_id": processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            }
            if cur_pixel_values is not None:
                gen_kwargs["pixel_values"] = cur_pixel_values
                gen_kwargs["image_grid_thw"] = cur_grid_thw

            with torch.inference_mode():
                out_ids = hf_model.generate(**gen_kwargs)

            new_ids_t = out_ids[0, cur_input_ids.shape[1] :]
            cur_input_ids = out_ids
            turns += 1
            turn_text = processor.tokenizer.decode(new_ids_t, skip_special_tokens=False)
            cur_resp_len = int(cur_input_ids.shape[1]) - init_prompt_len

        transcript_parts.append(turn_text)

        if cur_resp_len >= max_response_length or turns >= max_turns:
            break

        tool_calls = extract_tool_calls(turn_text)
        if not tool_calls:
            break

        add_messages, new_imgs = execute_tools_step(
            tool_calls=tool_calls,
            task=task,
            query_img_paths=query_img_paths,
            state=state,
            batch_size=batch_size,
            max_rejections=max_rejections,
            image_max_pixels=image_max_pixels,
            image_min_pixels=image_min_pixels,
            text_topk=text_topk,
            http_session=http_session,
            text_retrieval_url=text_retrieval_url,
            image_retrieval_url=image_retrieval_url,
            force_live_image_retrieval=force_live_image_retrieval,
        )

        if not add_messages:
            transcript_parts.append("\nassistant\n")
            if backend == "vllm":
                prompt_ids.extend(assistant_prefix_ids)
            else:
                cur_input_ids = torch.cat([cur_input_ids, assistant_prefix_tensor], dim=1)
        else:
            raw_tool_prompt = processor.apply_chat_template(
                add_messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            transcript_parts.append("\n" + processor.tokenizer.decode(
                processor.tokenizer.encode(raw_tool_prompt, add_special_tokens=False)[len(system_prompt_ids) :],
                skip_special_tokens=True,
            ))
            if backend == "vllm":
                tool_ids = processor.tokenizer.encode(raw_tool_prompt, add_special_tokens=False)
                appended_ids = tool_ids[len(system_prompt_ids) :]
                if (len(prompt_ids) + len(appended_ids) - init_prompt_len) >= max_response_length:
                    break
                prompt_ids.extend(appended_ids)
                if new_imgs:
                    all_images.extend(new_imgs)
            else:
                tool_inputs = processor(
                    text=[raw_tool_prompt],
                    images=new_imgs if new_imgs else None,
                    return_tensors="pt",
                )
                appended_t = tool_inputs["input_ids"][:, len(system_prompt_ids) :].to(device)
                if (int(cur_input_ids.shape[1]) + int(appended_t.shape[1]) - init_prompt_len) >= max_response_length:
                    break
                cur_input_ids = torch.cat([cur_input_ids, appended_t], dim=1)
                if "pixel_values" in tool_inputs and tool_inputs["pixel_values"] is not None:
                    new_pv = tool_inputs["pixel_values"].to(device, dtype=hf_model.dtype)
                    new_thw = tool_inputs["image_grid_thw"].to(device)
                    cur_pixel_values = (
                        new_pv if cur_pixel_values is None else torch.cat([cur_pixel_values, new_pv], dim=0)
                    )
                    cur_grid_thw = new_thw if cur_grid_thw is None else torch.cat([cur_grid_thw, new_thw], dim=0)

    full_output = "".join(transcript_parts)
    ans_matches = ANSWER_RE.findall(full_output)
    pred_answer = ans_matches[-1].strip() if ans_matches else ""

    gt_info = dict((row.get("reward_model") or {}).get("ground_truth") or {})
    extra_info = row.get("extra_info") or {}
    for k in ("data_id", "question_type", "data_type", "problem_type", "split", "id"):
        if k not in gt_info and k in extra_info:
            gt_info[k] = extra_info[k]
    orig_imgs = row.get("_orig_images") or row.get("images") or []
    if orig_imgs and "image_id" not in gt_info:
        gt_info["image_id"] = os.path.splitext(os.path.basename(str(orig_imgs[0])))[0]

    question_text = extract_question_text(row)
    clean_input = processor.tokenizer.decode(
        processor.tokenizer.encode(raw_prompt, add_special_tokens=False),
        skip_special_tokens=True,
    )
    entity_hit = check_entity_hit(task, state["selected_entities"], gt_info)
    split_lower = str(extra_info.get("split", "")).lower()

    return {
        "index": sample_idx,
        "task": task,
        "question": question_text,
        "input": clean_input,
        "output": full_output,
        "pred_answer": pred_answer,
        "selected_entities": {str(k): v for k, v in sorted(state["selected_entities"].items())},
        "gts": gt_info,
        "question_type": gt_info.get("question_type", extra_info.get("question_type", "")),
        "count_bridge": 1 if split_lower == "bridge" else 0,
        "count_compare": 1 if split_lower == "compare" else 0,
        "entity_hit": entity_hit,
        "rerank": 1.0 if entity_hit else 0.0,
        "rerank_count": state["rerank_calls"],
        "rerank_false_count": state["total_rejections"],
        "image_search_count": state["image_search_calls"],
        "text_search_count": state["text_search_calls"],
        "turns": turns,
    }


def load_dataset_rows(data_file: str) -> list[dict]:
    with open(data_file, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def parse_args() -> argparse.Namespace:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="MMAgent-R2 full-dataset and single-question inference")
    parser.add_argument("--task", required=True, choices=["infoseek", "evqa", "mmhops"])
    parser.add_argument("--backend", default="vllm", choices=["vllm", "transformers"])
    parser.add_argument("--model_path", required=True, help="Path or HuggingFace ID of MMAgent-R2 checkpoint")
    parser.add_argument(
        "--chat_template_path",
        default=os.path.join(repo_dir, "configs", "image_search_chat_template.jinja2"),
    )
    parser.add_argument("--tool_config_path", default="", help="Defaults to configs/<task>_tool_config.yaml")

    # Input sources: dataset file OR interactive single-question mode
    parser.add_argument("--data_file", default="", help="Evaluation dataset JSONL or JSON file")
    parser.add_argument("--query_images", nargs="+", default=[], help="Image path(s) for a custom question")
    parser.add_argument("--question", default="", help="Question about the supplied images")

    # Retrieval endpoints
    parser.add_argument(
        "--text_retrieval_url",
        default="http://127.0.0.1:8000/retrieve",
        help="URL of E5 + FAISS dense text retrieval server",
    )
    parser.add_argument(
        "--image_retrieval_url",
        default="",
        help="Optional URL of live EVA-CLIP-8B + FAISS visual retrieval server (e.g. http://127.0.0.1:7000/retrieve)",
    )
    parser.add_argument(
        "--force_live_image_retrieval",
        action="store_true",
        help="Always query --image_retrieval_url even when pre-retrieved candidates exist in --data_file",
    )

    # Path & staging options
    parser.add_argument(
        "--path_remap",
        action="append",
        default=[],
        help="Remap image path prefixes as OLD_PREFIX=NEW_PREFIX (can be passed multiple times)",
    )
    parser.add_argument("--stage_images_dir", default="", help="Optional local cache dir (e.g. /tmp/mmagent_cache)")
    parser.add_argument("--candidate_tar_path", default="", help="Optional packed candidate images .tar fallback")
    parser.add_argument("--candidate_lmdb_path", default="", help="Optional candidate images .lmdb fallback")

    parser.add_argument("--reject_prompt_token", default="False", choices=["False", "Reject"])

    # Generation hyperparameters
    parser.add_argument("--max_turns", type=int, default=0, help="0 = use task default (7/8/10)")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=0, help="0 = use task default (20000/25000)")
    parser.add_argument("--max_response_length", type=int, default=0, help="0 = use task default (12000/16000)")
    parser.add_argument("--tp_size", type=int, default=1, help="vLLM tensor_parallel_size")
    parser.add_argument("--max_num_seqs", type=int, default=1, help="Maximum concurrent sequences for vLLM")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--attn_implementation", default="auto", choices=["auto", "flash_attention_2", "sdpa"])

    # Outputs
    parser.add_argument("--output_jsonl", default="", help="Output JSONL file for official evaluation scripts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    if args.data_file:
        if args.query_images or args.question:
            raise SystemExit("Use --data_file or --query_images with --question separately.")
        if not args.output_jsonl:
            raise SystemExit("Provide --output_jsonl to save the dataset predictions.")
    elif not (args.query_images and args.question):
        raise SystemExit("Provide --data_file or supply both --query_images and --question.")

    tool_config_path = args.tool_config_path or os.path.join(repo_dir, "configs", f"{args.task}_tool_config.yaml")
    defaults = TASK_DEFAULTS[args.task]
    max_turns = args.max_turns or defaults["max_turns"]
    max_model_len = args.max_model_len or defaults["max_model_len"]
    max_response_length = args.max_response_length or defaults["max_response_length"]

    path_remaps: list[tuple[str, str]] = []
    for spec in args.path_remap:
        if "=" not in spec:
            raise SystemExit(f"Invalid --path_remap {spec!r}; expected OLD_PREFIX=NEW_PREFIX")
        old_p, new_p = spec.split("=", 1)
        path_remaps.append((old_p, new_p))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"=== MMAgent-R2 Inference (task={args.task} | backend={args.backend} | device={gpu_name}) ===")

    single_question = not args.data_file
    if single_question:
        img_tags = "".join("<image>\n" for _ in args.query_images)
        samples = [
            {
                "prompt": [{"role": "user", "content": f"{img_tags}{args.question}"}],
                "images": list(args.query_images),
                "reward_model": {"ground_truth": {}},
                "extra_info": {"image_retrieved": []},
            }
        ]
    else:
        samples = load_dataset_rows(args.data_file)
        print(f"Loaded {len(samples)} rows from {args.data_file}")

    if args.stage_images_dir:
        stage_dir = os.path.join(args.stage_images_dir, args.task)
        copied, missing = stage_images_to_local(
            samples=samples,
            cache_dir=stage_dir,
            path_remaps=path_remaps,
            candidate_tar_path=args.candidate_tar_path,
            candidate_lmdb_path=args.candidate_lmdb_path,
        )
        print(f"Staged images to {stage_dir}: copied={copied}, missing={missing}")

    with open(tool_config_path, "r", encoding="utf-8") as f:
        tool_cfg = yaml.safe_load(f)
    tool_schemas = [t["tool_schema"] for t in tool_cfg["tools"]]
    img_cfg = tool_cfg["tools"][0].get("config", {})
    rerank_cfg = tool_cfg["tools"][1].get("config", {})
    txt_cfg = tool_cfg["tools"][2].get("config", {}) if len(tool_cfg["tools"]) > 2 else {}

    batch_size = int(img_cfg.get("batch_size", 5))
    image_max_pixels = int(img_cfg.get("image_max_pixels", 100352))
    image_min_pixels = int(img_cfg.get("image_min_pixels", 3136))
    max_rejections = int(rerank_cfg.get("max_rejections", 2))
    text_topk = int(txt_cfg.get("topk", 3))

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if args.chat_template_path and os.path.exists(args.chat_template_path):
        with open(args.chat_template_path, "r", encoding="utf-8") as f:
            tmpl = f.read()
        processor.chat_template = tmpl
        processor.tokenizer.chat_template = tmpl
    system_prompt_ids, assistant_prefix_ids = initialize_chat_affixes(processor.tokenizer)
    user_prefix = build_user_prefix(args.task, reject_token=args.reject_prompt_token)

    http_session = requests.Session()
    http_session.trust_env = False

    llm = None
    sampling_params = None
    hf_model = None
    fast_stop = None
    stopping_criteria_list = None

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=args.model_path,
            dtype="bfloat16",
            tensor_parallel_size=args.tp_size,
            max_model_len=max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            limit_mm_per_prompt={"image": 32},
            trust_remote_code=True,
            disable_log_stats=True,
        )
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_new_tokens,
            stop=STOP_STRINGS,
            include_stop_str_in_output=True,
            repetition_penalty=1.0,
        )
    else:
        fast_stop = FastStopTagCriteria(processor.tokenizer, STOP_STRINGS)
        stopping_criteria_list = StoppingCriteriaList([fast_stop])
        attn_impl = args.attn_implementation
        if attn_impl == "auto":
            try:
                import flash_attn  # noqa: F401

                attn_impl = "flash_attention_2"
            except ImportError:
                attn_impl = "sdpa"
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError as exc:
            raise ImportError("Qwen3-VL requires `transformers>=4.57.0` (e.g. `pip install transformers==4.57.3`).") from exc

        hf_model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        ).to(device).eval()
    print(f"Loaded {args.backend} model")

    out_f = None
    if args.output_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
        out_f = open(args.output_jsonl, "w", encoding="utf-8")

    try:
        for idx, row in enumerate(tqdm(samples, desc=f"Inference ({args.task})", disable=single_question)):
            rec = run_single_sample(
                row=row,
                sample_idx=idx,
                task=args.task,
                backend=args.backend,
                user_prefix=user_prefix,
                processor=processor,
                tool_schemas=tool_schemas,
                system_prompt_ids=system_prompt_ids,
                assistant_prefix_ids=assistant_prefix_ids,
                http_session=http_session,
                text_retrieval_url=args.text_retrieval_url,
                image_retrieval_url=args.image_retrieval_url,
                force_live_image_retrieval=args.force_live_image_retrieval,
                path_remaps=path_remaps,
                batch_size=batch_size,
                max_rejections=max_rejections,
                image_max_pixels=image_max_pixels,
                image_min_pixels=image_min_pixels,
                text_topk=text_topk,
                max_turns=max_turns,
                max_new_tokens=args.max_new_tokens,
                max_response_length=max_response_length,
                llm=llm,
                sampling_params=sampling_params,
                hf_model=hf_model,
                fast_stop=fast_stop,
                stopping_criteria_list=stopping_criteria_list,
                device=device,
            )

            if single_question:
                print("\n--- Multi-Turn Agent Trajectory ---")
                print(rec["output"])
                print("\n--- Predicted Answer ---")
                print(rec["pred_answer"])

            if out_f is not None:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
    finally:
        if out_f is not None:
            out_f.close()

    if args.output_jsonl:
        print(f"Wrote {len(samples)} predictions to {args.output_jsonl}")


if __name__ == "__main__":
    main()
