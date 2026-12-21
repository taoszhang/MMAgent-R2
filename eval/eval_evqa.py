#!/usr/bin/env python3
"""Standalone Encyclopedic-VQA (E-VQA) Evaluator for MMAgent-R2.

Supports:
  - Official E-VQA evaluation (Exact Match + TensorFlow Hub BEM) by default.
  - Diagnostic Exact Match + multi-answer set-IoU evaluation with explicit `--no_bem`.
  - Reports Single-Hop (`templated` + `automatic` + `multi_answer`), `2_hop`, `All`, and `Ident.%`.
"""

import argparse
import json
import os
import re
import string
import sys
from collections import defaultdict

from tqdm import tqdm

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
RERANK_RE = re.compile(r"<rerank>([^<]+)</rerank>")
QUESTION_TYPES = ("templated", "automatic", "multi_answer", "2_hop")
SINGLE_HOP_TYPES = ("templated", "automatic", "multi_answer")

_EM_PUNCT = set(string.punctuation + "\u2018\u2019\u00b4`_")
_EM_DIGITS = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "entailment": "yes",
    "true": "yes",
    "contradiction": "no",
    "false": "no",
}


def preprocess_answer(ans: str) -> str:
    ans = ans.lower().replace("\n", " ").replace("\t", " ").strip()
    ans = "".join("" if c in _EM_PUNCT else c for c in ans)
    ans = re.sub(r"\b(the answer is|a|an|the)\b", " ", ans)
    ans = " ".join(_EM_DIGITS.get(w, w) for w in ans.split())
    return " ".join(ans.split())


def exact_match_fallback(candidate: str, references: list[str], question_type: str) -> float:
    if not preprocess_answer(candidate):
        return 0.0
    for ref in references:
        raw_ref = str(ref)
        if question_type == "multi_answer":
            ref_items = {preprocess_answer(s) for s in raw_ref.split("&&") if preprocess_answer(s)}
            cand_items = {
                preprocess_answer(s)
                for s in candidate.replace(" and ", ",").replace(" & ", ",").split(",")
                if preprocess_answer(s)
            }
            if ref_items and (len(ref_items & cand_items) / len(ref_items | cand_items)) >= 0.5:
                return 1.0
        else:
            prep_ref = preprocess_answer(raw_ref)
            if prep_ref and preprocess_answer(candidate) == prep_ref:
                return 1.0
    return 0.0


def load_bem(bem_eval_dir: str):
    evaluator_path = os.path.join(bem_eval_dir, "evaluation_utils.py")
    if not os.path.isfile(evaluator_path):
        raise FileNotFoundError(f"Missing E-VQA evaluator: {evaluator_path}")
    try:
        import tensorflow as tf

        for gpu in tf.config.experimental.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
        if bem_eval_dir not in sys.path:
            sys.path.insert(0, bem_eval_dir)
        from evaluation_utils import evaluate_example, initialize_encyclopedic_vqa_evaluation_function

        # evaluate_example uses this same cached initializer. Importing it alone does not load the model.
        initialize_encyclopedic_vqa_evaluation_function()
    except Exception as exc:
        raise RuntimeError(
            'BEM initialization failed. Install the .[bem] dependencies and check EVQA_BEM_MODEL_PATH. '
            'Use --no_bem only for diagnostic scores.'
        ) from exc
    print(f"[eval_evqa] Initialized official BEM evaluator from {bem_eval_dir}")
    return evaluate_example


def extract_prediction(item: dict) -> str:
    if "pred_answer" in item:
        answer = item["pred_answer"]
        return "" if answer is None else str(answer).strip()
    out = str(item.get("output") or "")
    matches = ANSWER_RE.findall(out)
    if matches:
        return matches[-1].strip()
    # Preserve plain legacy answers, but never pass an unfinished trajectory to BEM.
    if re.search(r"<(?:reason|search_call|rerank|answer)>", out):
        return ""
    return out.strip()


def extract_question(item: dict) -> str:
    if item.get("question"):
        return str(item["question"]).strip()
    inp = str(item.get("input", ""))
    m = re.search(r"Question:\s*\n*\n*(.*?)\n", inp)
    return m.group(1).strip() if m else ""


def normalize_entity(s: str) -> str:
    return s.lower().strip().replace("_", " ").replace("-", " ")


def extract_selected_entities(item: dict) -> list[str]:
    if isinstance(item.get("selected_entities"), dict) and item["selected_entities"]:
        return [str(v) for v in item["selected_entities"].values() if v]
    out = str(item.get("output", ""))
    return [m.strip() for m in RERANK_RE.findall(out) if m.strip() and m.strip().lower() not in ("false", "reject")]


def main() -> None:
    default_bem_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encyclopedic_vqa_eval")
    parser = argparse.ArgumentParser(description="MMAgent-R2 Encyclopedic-VQA Evaluator")
    parser.add_argument("--result_file", required=True, help="Predictions JSONL from inference.py")
    parser.add_argument(
        "--bem_eval_dir",
        default=default_bem_dir,
        help="Dir containing official E-VQA evaluation_utils.py (defaults to bundled eval/encyclopedic_vqa_eval)",
    )
    parser.add_argument("--no_bem", action="store_true", help="Use diagnostic Exact Match and multi-answer set-IoU only")
    parser.add_argument("--output_json", default="", help="Optional path to save evaluation metrics JSON")
    args = parser.parse_args()

    with open(args.result_file, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(results)} predictions from {args.result_file}")

    bem_fn = None if args.no_bem else load_bem(args.bem_eval_dir)

    per_type = defaultdict(lambda: {"correct": 0.0, "total": 0})
    ident_hits: list[int] = []

    for row_number, item in enumerate(tqdm(results, desc="Evaluating E-VQA"), start=1):
        gts = item.get("gts") or {}
        answers = gts.get("answer", [])
        qt = item.get("question_type") or gts.get("question_type", "templated")
        if qt not in QUESTION_TYPES:
            qt = "templated"
        cand = extract_prediction(item)

        if not cand or not answers:
            sc = 0.0
        elif bem_fn is not None:
            q_text = extract_question(item)
            try:
                sc = float(bem_fn(q_text, answers, cand, qt))
            except Exception as exc:
                raise RuntimeError(f"BEM scoring failed at prediction {row_number} in {args.result_file}") from exc
        else:
            sc = exact_match_fallback(cand, answers, qt)

        per_type[qt]["correct"] += sc
        per_type[qt]["total"] += 1

        entity = gts.get("entity", "")
        if entity:
            sels = extract_selected_entities(item)
            ident_hits.append(int(any(normalize_entity(s) == normalize_entity(entity) for s in sels)))

    total_c = sum(v["correct"] for v in per_type.values())
    total_n = sum(v["total"] for v in per_type.values())
    sh_c = sum(per_type[t]["correct"] for t in SINGLE_HOP_TYPES)
    sh_n = sum(per_type[t]["total"] for t in SINGLE_HOP_TYPES)

    overall_acc = (total_c / total_n * 100) if total_n else 0.0
    sh_acc = (sh_c / sh_n * 100) if sh_n else 0.0
    ident_acc = (sum(ident_hits) / len(ident_hits) * 100) if ident_hits else 0.0

    print("\n" + "=" * 64)
    print(f"  Encyclopedic-VQA Evaluation Summary (BEM={'ON' if bem_fn else 'OFF/EM'})")
    print("=" * 64)
    print(f"  Single-Hop Acc:         {sh_acc:6.2f}%  ({sh_c:.0f}/{sh_n})")
    print(f"  Overall (All) Acc:      {overall_acc:6.2f}%  ({total_c:.0f}/{total_n})")
    for qt in QUESTION_TYPES:
        st = per_type[qt]
        pct = (st["correct"] / st["total"] * 100) if st["total"] else 0.0
        print(f"    - {qt:<14s}:     {pct:6.2f}%  ({st['correct']:.0f}/{st['total']})")
    print(f"  Entity Ident. (Ident.): {ident_acc:6.2f}%  (n={len(ident_hits)})")
    print("=" * 64)

    if args.output_json:
        report = {
            "num_samples": total_n,
            "bem_enabled": bem_fn is not None,
            "single_hop_acc": round(sh_acc, 2),
            "overall_acc": round(overall_acc, 2),
            "entity_identification_acc": round(ident_acc, 2),
            "per_type_acc": {
                qt: round((per_type[qt]["correct"] / per_type[qt]["total"] * 100) if per_type[qt]["total"] else 0.0, 2)
                for qt in QUESTION_TYPES
            },
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
