#!/usr/bin/env python3
"""Standalone InfoSeek Official Evaluator for MMAgent-R2.

Supports:
  1) Official split evaluation (`Unseen-Question`, `Unseen-Entity`, and `Harmonic Mean All`)
     when `--infoseek_val_jsonl` (official `infoseek_val.jsonl`) is provided.
  2) Self-contained evaluation directly from `gts` embedded in `inference.py` output JSONL
     when official reference files are unavailable.
"""

import argparse
import json
import math
import re
import string
from collections import defaultdict
from typing import Any, Generator

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
RERANK_RE = re.compile(r"<rerank>([^<]+)</rerank>")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_score(prediction: str, ground_truth: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def safe_division(x: float, y: float) -> float:
    return x / y if y != 0 else 0.0


def harmonic_mean(a: float, b: float) -> float:
    sa = a if a > 0 else 1e-12
    sb = b if b > 0 else 1e-12
    return 2.0 / (1.0 / sa + 1.0 / sb)


def find_all(s: str, ch: str) -> Generator[int, None, None]:
    idx = s.find(ch)
    while idx != -1:
        yield idx
        idx = s.find(ch, idx + 1)


def clean_str_range(text: str) -> str:
    idxs = {i for i in find_all(text, "-") if i >= 1 and text[i - 1].isdigit()}
    return "".join(" - " if i in idxs else c for i, c in enumerate(text))


def process_numerical_answer(string_number: str) -> float | list[float]:
    cleaned = clean_str_range(str(string_number))
    raw_nums = re.findall(r"[-+]?[.]?[\d]+(?:,\d\d\d)*[\.]?\d*(?:[eE][-+]?\d+)?", cleaned)
    raw_nums = [n.replace(",", "").strip(".") for n in raw_nums]
    nums: list[float] = []
    for n in raw_nums:
        if not n or n in ("+", "-"):
            continue
        if n.count(".") > 1:
            n = n.split(".")[0]
        try:
            nums.append(float(n))
        except ValueError:
            pass
    if len(nums) >= 2:
        a, b = nums[0], nums[1]
        return [a, b] if a <= b else a
    if len(nums) == 1:
        return nums[0]
    return [0.0, 0.0]


def range_iou(x_list: list[float], y_list: list[float]) -> float:
    min1, max1 = min(x_list), max(x_list)
    min2, max2 = min(y_list), max(y_list)
    overlap = max(0.0, min(max1, max2) - max(min1, min2))
    len1 = (max1 - min1) + 1e-12
    len2 = (max2 - min2) + 1e-12
    return safe_division(overlap, len1 + len2 - overlap)


def metric_numerical_range(pred: float | list[float], answer: list[float], tolerance: float = 0.1) -> int:
    if len(answer) == 1:
        val = answer[0]
        ans_range = [val * (1 - tolerance), val * (1 + tolerance)]
    else:
        ans_range = [min(answer), max(answer)]

    if not isinstance(pred, list):
        return int(ans_range[0] <= pred <= ans_range[1])
    if ans_range[0] <= pred[0] <= ans_range[1] and ans_range[0] <= pred[1] <= ans_range[1]:
        return 1
    return int(range_iou(pred, ans_range) >= 0.5 - 1e-12)


def numerical_bounds(answer_eval: list[Any] | dict) -> list[float]:
    """Read an official InfoSeek range or a flat list from an inference record."""
    first = answer_eval[0] if isinstance(answer_eval, list) and answer_eval else answer_eval
    if isinstance(first, dict):
        bounds = first.get("range")
        if not isinstance(bounds, list) or len(bounds) < 2:
            raise ValueError("Expected two bounds in the InfoSeek numerical range")
        answer_eval = bounds[:2]
    values = [float(x) for x in answer_eval]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected finite InfoSeek numerical bounds")
    return values


def score_single(prediction: str, answer_eval: list[Any] | dict, qtype: str) -> int:
    if not prediction or not answer_eval:
        return 0
    if qtype.lower() == "numerical":
        return metric_numerical_range(process_numerical_answer(prediction), numerical_bounds(answer_eval))
    return max(exact_match_score(prediction, str(gt)) for gt in answer_eval)


def extract_prediction(item: dict) -> str:
    if item.get("pred_answer"):
        return str(item["pred_answer"]).strip()
    out = str(item.get("output", ""))
    matches = ANSWER_RE.findall(out)
    return matches[-1].strip() if matches else out.strip()


def extract_question(item: dict) -> str:
    if item.get("question"):
        return str(item["question"]).strip()
    inp = str(item.get("input", ""))
    m = re.search(r"Question:\s*(.+?)(?:\n+assistant|$)", inp, re.DOTALL)
    return m.group(1).strip() if m else ""


def normalize_entity(s: str) -> str:
    return s.lower().strip().replace("_", " ").replace("-", " ")


def extract_selected_entities(item: dict) -> list[str]:
    if isinstance(item.get("selected_entities"), dict) and item["selected_entities"]:
        return [str(v) for v in item["selected_entities"].values() if v]
    out = str(item.get("output", ""))
    sels = []
    for m in RERANK_RE.findall(out):
        ent = m.strip()
        if ent and ent.lower() not in ("false", "reject"):
            sels.append(ent)
    return sels


def load_official_infoseek_refs(
    val_jsonl: str, qtype_jsonl: str = ""
) -> tuple[dict[str, dict], dict[tuple[str, str], dict], dict[str, list[dict]]]:
    qtypes = {}
    if qtype_jsonl:
        with open(qtype_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    qtypes[obj["data_id"]] = obj.get("question_type", "").lower()

    by_id: dict[str, dict] = {}
    by_img_q: dict[tuple[str, str], dict] = {}
    by_q: dict[str, list[dict]] = defaultdict(list)
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            did = obj.get("data_id", "")
            img_id = obj.get("image_id", "")
            ans_eval = obj.get("answer_eval", obj.get("answer", []))
            qt = qtypes.get(did)
            if not qt:
                is_numeric = isinstance(ans_eval, dict) or (ans_eval and not isinstance(ans_eval[0], str))
                qt = "numerical" if is_numeric else "string"
            if qt == "numerical":
                try:
                    ans_eval = numerical_bounds(ans_eval)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numerical reference for {did}") from exc
            rec = {
                "data_id": did,
                "image_id": img_id,
                "data_split": obj.get("data_split", ""),
                "question_type": qt.lower(),
                "answer_eval": ans_eval,
                "question": obj.get("question", "").strip(),
            }
            if did:
                by_id[did] = rec
            if img_id and rec["question"]:
                by_img_q[(img_id, rec["question"])] = rec
            if rec["question"]:
                by_q[rec["question"]].append(rec)
    return by_id, by_img_q, by_q


def main() -> None:
    parser = argparse.ArgumentParser(description="MMAgent-R2 InfoSeek Official Evaluator")
    parser.add_argument("--result_file", required=True, help="Predictions JSONL from inference.py")
    parser.add_argument("--infoseek_val_jsonl", default="", help="Optional official infoseek_val.jsonl for U-Q/U-E split")
    parser.add_argument("--infoseek_qtype_jsonl", default="", help="Optional official infoseek_val_qtype.jsonl")
    parser.add_argument("--output_json", default="", help="Optional path to save evaluation metrics JSON")
    args = parser.parse_args()

    with open(args.result_file, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(results)} predictions from {args.result_file}")

    by_id, by_img_q, by_q = ({}, {}, {})
    if args.infoseek_val_jsonl:
        by_id, by_img_q, by_q = load_official_infoseek_refs(args.infoseek_val_jsonl, args.infoseek_qtype_jsonl)

    split_scores: dict[str, list[int]] = defaultdict(list)
    type_scores: dict[str, list[int]] = defaultdict(list)
    all_scores: list[int] = []
    ident_hits: list[int] = []

    for item in results:
        gts = item.get("gts") or {}
        pred = extract_prediction(item)
        did = gts.get("data_id", "")
        img_id = gts.get("image_id", "")
        entity = gts.get("entity", "")
        question = extract_question(item)

        ref = None
        if did and did in by_id:
            ref = by_id[did]
        elif img_id and (img_id, question) in by_img_q:
            ref = by_img_q[(img_id, question)]
        elif question in by_q and len(by_q[question]) == 1:
            ref = by_q[question][0]
        if ref is not None:
            ans_eval = ref["answer_eval"]
            qtype = ref["question_type"]
            dsplit = ref["data_split"]
        else:
            ans_eval = gts.get("answer", [])
            qtype = str(gts.get("data_type", "string")).lower()
            dsplit = str(gts.get("data_split", gts.get("split", "overall"))).lower()

        sc = score_single(pred, ans_eval, qtype)
        all_scores.append(sc)
        type_scores[qtype].append(sc)
        if "unseen_question" in dsplit:
            split_scores["unseen_question"].append(sc)
        elif "unseen_entity" in dsplit:
            split_scores["unseen_entity"].append(sc)

        if entity:
            sels = extract_selected_entities(item)
            hit = int(any(normalize_entity(s) == normalize_entity(entity) for s in sels))
            ident_hits.append(hit)

    overall_acc = safe_division(sum(all_scores), len(all_scores)) * 100
    ident_acc = safe_division(sum(ident_hits), len(ident_hits)) * 100

    report: dict[str, Any] = {
        "num_samples": len(all_scores),
        "overall_arithmetic_acc": round(overall_acc, 2),
        "entity_identification_acc": round(ident_acc, 2),
        "per_type_acc": {
            k: round(safe_division(sum(v), len(v)) * 100, 2) for k, v in sorted(type_scores.items())
        },
    }

    print("\n" + "=" * 64)
    print("  InfoSeek Evaluation Summary")
    print("=" * 64)
    if split_scores["unseen_question"] and split_scores["unseen_entity"]:
        uq = safe_division(sum(split_scores["unseen_question"]), len(split_scores["unseen_question"])) * 100
        ue = safe_division(sum(split_scores["unseen_entity"]), len(split_scores["unseen_entity"])) * 100
        hm = harmonic_mean(uq, ue)
        report["unseen_question_acc"] = round(uq, 2)
        report["unseen_entity_acc"] = round(ue, 2)
        report["official_harmonic_mean_all"] = round(hm, 2)
        print(f"  Unseen-Question (U-Q):  {uq:6.2f}%  (n={len(split_scores['unseen_question'])})")
        print(f"  Unseen-Entity   (U-E):  {ue:6.2f}%  (n={len(split_scores['unseen_entity'])})")
        print(f"  Official All (H-Mean):  {hm:6.2f}%")
    print(f"  Arithmetic Mean Acc:    {overall_acc:6.2f}%  (n={len(all_scores)})")
    for k, v in sorted(type_scores.items()):
        print(f"    - {k:<12s}:       {safe_division(sum(v), len(v)) * 100:6.2f}%  (n={len(v)})")
    print(f"  Entity Ident. (Ident.): {ident_acc:6.2f}%  (n={len(ident_hits)})")
    print("=" * 64)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
