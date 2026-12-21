#!/usr/bin/env bash
# Run full inference and scoring for one dataset from the repository root.
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: bash scripts/run_examples.sh {infoseek|evqa|mmhops}" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
task="$1"
data="${DATA_ROOT:-./data}"
output="${OUTPUT_DIR:-./outputs}"
predictions="$output/${task}_preds.jsonl"
eval_args=()
port=8000

case "$task" in
  infoseek)
    checkpoint=MMAgent-R2-8B-InfoSeek
    dataset=infoseek_val_top15.jsonl
    paths=(infoseek_val_images="$data/infoseek_val_images"
           wikipedia_images_full="$data/wikipedia_100k/wikipedia_images_full")
    eval_args=(--infoseek_val_jsonl "$data/infoseek_val.jsonl"
               --infoseek_qtype_jsonl "$data/infoseek_val_qtype.jsonl")
    ;;
  evqa)
    checkpoint=MMAgent-R2-8B-EVQA
    dataset=evqa_test_top15.jsonl
    paths=(iNaturalist_2021="$data/iNaturalist_2021"
           google-landmark="$data/google-landmark"
           candidate_images_jpg="$data/WikiWeb2M/image/candidate_images_jpg")
    port=8001
    ;;
  mmhops)
    checkpoint=MMAgent-R2-8B-MMHops
    dataset=mmhops_test_top15.jsonl
    paths=(infoseek_val_images="$data/infoseek_val_images"
           infoseek_images="$data/infoseek_images"
           wikipedia_images_full="$data/wikipedia_100k/wikipedia_images_full")
    ;;
  *)
    echo "Choose infoseek, evqa or mmhops." >&2
    exit 2
    ;;
esac

remaps=()
for path in "${paths[@]}"; do
  remaps+=(--path_remap "$path")
done

python inference.py \
  --task "$task" \
  --backend "${BACKEND:-vllm}" \
  --model_path "${MODEL_PATH:-taoszhang/$checkpoint}" \
  --data_file "$data/MMAgent-R2-Eval/eval_data/$dataset" \
  "${remaps[@]}" \
  --text_retrieval_url "${TEXT_RETRIEVAL_URL:-http://127.0.0.1:$port/retrieve}" \
  --output_jsonl "$predictions"

python "eval/eval_${task}.py" \
  --result_file "$predictions" "${eval_args[@]}" \
  --output_json "$output/${task}_metrics.json"
