#!/usr/bin/env python3
"""Standalone MMHops Official Evaluator for MMAgent-R2.

Evaluates VQA accuracy and multi-image entity identification accuracy (`Ident.%`)
on MMHops `Bridging` and `Comparison` splits across `String`, `Numerical`, and `Time`.
"""

import argparse
import json
import re
import string
from collections import defaultdict
from typing import Any, Generator

try:
    from word2number import w2n
except ImportError:
    w2n = None

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
RERANK_RE = re.compile(r"<rerank>([^<]+)</rerank>")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_score(pred: str, gt: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gt))


def safe_division(x: float, y: float) -> float:
    return x / y if y != 0 else 0.0


def find_all(s: str, ch: str) -> Generator[int, None, None]:
    idx = s.find(ch)
    while idx != -1:
        yield idx
        idx = s.find(ch, idx + 1)


def clean_str_range(text: str) -> str:
    idxs = {i for i in find_all(text, "-") if i >= 1 and text[i - 1].isdigit()}
    return "".join(" - " if i in idxs else c for i, c in enumerate(text))


def replace_number_words(text: str) -> str:
    if w2n is None:
        return text
    pattern = re.compile(
        r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
        r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
        r"eighty|ninety|hundred|thousand|million|billion|trillion|"
        r"point|and|[-\s])+\b",
        re.IGNORECASE,
    )

    def _conv(m):
        try:
            return str(w2n.word_to_num(m.group()))
        except ValueError:
            return m.group()

    return pattern.sub(_conv, text)


def process_numerical_answer(string_number: str) -> float | list[float]:
    try:
        cleaned = replace_number_words(str(string_number))
    except Exception:
        cleaned = str(string_number)
    cleaned = clean_str_range(cleaned)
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


def evaluate_single(pred: str, answer_list: list[Any], problem_type: str) -> int:
    if not pred or not answer_list:
        return 0
    pt = problem_type.lower()
    if pt == "numerical":
        try:
            pred_val = process_numerical_answer(pred)
            ans_floats = [float(a) for a in answer_list]
            return metric_numerical_range(pred_val, ans_floats)
        except Exception:
            return 0
    return max(exact_match_score(pred, str(gt)) for gt in answer_list)


def extract_prediction(item: dict) -> str:
    if item.get("pred_answer"):
        return str(item["pred_answer"]).strip()
    out = str(item.get("output", ""))
    matches = ANSWER_RE.findall(out)
    return matches[-1].strip() if matches else out.strip()


def normalize_entity(s: str) -> str:
    return s.lower().strip().replace("_", " ").replace("-", " ")


def extract_selected_entities(item: dict) -> set[str]:
    if isinstance(item.get("selected_entities"), dict) and item["selected_entities"]:
        return {normalize_entity(str(v)) for v in item["selected_entities"].values() if v}
    out = str(item.get("output", ""))
    return {
        normalize_entity(m.strip())
        for m in RERANK_RE.findall(out)
        if m.strip() and m.strip().lower() not in ("false", "reject")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MMAgent-R2 MMHops Official Evaluator")
    parser.add_argument("--result_file", required=True, help="Predictions JSONL from inference.py")
    parser.add_argument("--test_data_file", default="", help="Optional MMHops test JSONL for problem_type lookup")
    parser.add_argument("--output_json", default="", help="Optional path to save evaluation metrics JSON")
    args = parser.parse_args()

    idx2meta = {}
    if args.test_data_file:
        with open(args.test_data_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    obj = json.loads(line)
                    ex = obj.get("extra_info") or {}
                    idx2meta[idx] = {
                        "split": str(ex.get("split", "")).lower(),
                        "problem_type": str(ex.get("problem_type", ex.get("data_type", "string"))).lower(),
                    }

    with open(args.result_file, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(results)} predictions from {args.result_file}")

    stats = {
        "bridge": defaultdict(list),
        "compare": defaultdict(list),
        "overall": defaultdict(list),
    }
    ident_stats = {"bridge": [], "compare": [], "overall": []}

    for i, item in enumerate(results):
        gts = item.get("gts") or {}
        answers = gts.get("answer", [])
        rec_idx = item.get("index", i)
        meta = idx2meta.get(rec_idx, {})

        ptype = meta.get("problem_type") or str(gts.get("problem_type", gts.get("data_type", "string"))).lower()
        split = meta.get("split") or str(gts.get("split", "")).lower()
        if not split:
            if item.get("count_bridge", 0) > 0:
                split = "bridge"
            elif item.get("count_compare", 0) > 0:
                split = "compare"

        pred = extract_prediction(item)
        sc = evaluate_single(pred, answers, ptype)
        stats["overall"]["all"].append(sc)
        stats["overall"][ptype].append(sc)
        if split in ("bridge", "compare"):
            stats[split]["all"].append(sc)
            stats[split][ptype].append(sc)

        gt_entities = [normalize_entity(e) for e in (gts.get("entities") or []) if e]
        if gt_entities:
            chosen = extract_selected_entities(item)
            # Sample is correct only when all query images' entities are simultaneously matched (Sec. 4.2.2)
            hit = int(all(ge in chosen for ge in gt_entities))
            ident_stats["overall"].append(hit)
            if split in ("bridge", "compare"):
                ident_stats[split].append(hit)

    def _pct(lst: list[int]) -> float:
        return safe_division(sum(lst), len(lst)) * 100

    print("\n" + "=" * 64)
    print("  MMHops Evaluation Summary")
    print("=" * 64)
    for split_key, title in (("bridge", "Bridging"), ("compare", "Comparison"), ("overall", "Overall")):
        all_lst = stats[split_key]["all"]
        id_lst = ident_stats[split_key]
        print(
            f"  {title:<12s} VQA Acc: {_pct(all_lst):6.2f}% ({sum(all_lst)}/{len(all_lst)}) | "
            f"Ident.: {_pct(id_lst):6.2f}%"
        )
        for pt in ("string", "numerical", "time"):
            pt_lst = stats[split_key].get(pt, [])
            if pt_lst:
                print(f"    - {pt.capitalize():<10s}: {_pct(pt_lst):6.2f}% ({sum(pt_lst)}/{len(pt_lst)})")
    print("=" * 64)

    if args.output_json:
        report = {
            "num_samples": len(stats["overall"]["all"]),
            "bridging_acc": round(_pct(stats["bridge"]["all"]), 2),
            "comparison_acc": round(_pct(stats["compare"]["all"]), 2),
            "overall_acc": round(_pct(stats["overall"]["all"]), 2),
            "bridging_ident_acc": round(_pct(ident_stats["bridge"]), 2),
            "comparison_ident_acc": round(_pct(ident_stats["compare"]), 2),
            "overall_ident_acc": round(_pct(ident_stats["overall"]), 2),
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
