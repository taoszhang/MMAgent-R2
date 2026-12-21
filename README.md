# MMAgent-R²: Learning to Rerank and Reject for Agentic mRAG

MMAgent-R² is a multimodal retrieval-augmented generation (mRAG) agent for knowledge-based visual question answering. Trained with reinforcement learning, it compares retrieved images with the query image to **rerank candidate entities**. If none match, it can **reject the entire batch** and retrieve new candidates. Once it identifies the entity, it uses evidence from Wikipedia to answer the question. This repository provides inference, retrieval, and evaluation code for InfoSeek, E-VQA, and MMHops.

[📄 Paper](https://arxiv.org/abs/2607.07383) · [🖼️ ECCV 2026 Poster](https://eccv.ecva.net/virtual/2026/poster/4250) · [🤗 Hugging Face](https://huggingface.co/collections/taoszhang/mmagent-r2-6b22a925040ab5940c4f2ff0)

![MMAgent-R² rejects visually similar buildings, identifies the church and retrieves the year it was built.](assets/teaser.png)

<details>
<summary>View the model and training framework</summary>

![MMAgent-R² framework for visual reranking, batch rejection and text retrieval](assets/overview.png)

</details>

## Models

| Benchmark | 8B checkpoint |
| --- | --- |
| InfoSeek | [🤗 MMAgent-R2-8B-InfoSeek](https://huggingface.co/taoszhang/MMAgent-R2-8B-InfoSeek) |
| E-VQA | [🤗 MMAgent-R2-8B-EVQA](https://huggingface.co/taoszhang/MMAgent-R2-8B-EVQA) |
| MMHops | [🤗 MMAgent-R2-8B-MMHops](https://huggingface.co/taoszhang/MMAgent-R2-8B-MMHops) |

## Data and retrieval

| Resource | Used by | Download |
| --- | --- | --- |
| Top-15 image candidates per query (JSONL) | InfoSeek, E-VQA, MMHops | [MMAgent-R2-Eval](https://huggingface.co/datasets/taoszhang/MMAgent-R2-Eval/tree/main/eval_data) |
| EVA-CLIP visual index and metadata | InfoSeek, MMHops | [MMAgent-R2-Eval](https://huggingface.co/datasets/taoszhang/MMAgent-R2-Eval/tree/main/image) |
| E5 text index and Wikipedia corpus | InfoSeek, MMHops | [MMhops-KB](https://huggingface.co/datasets/taoszhang/MMhops-KB) |
| Wikipedia entity images | InfoSeek, MMHops | [OVEN](https://huggingface.co/datasets/ychenNLP/oven) |
| Wikipedia knowledge base and entity images | E-VQA | [Encyclopedic-VQA](https://github.com/google-research/google-research/tree/master/encyclopedic_vqa) · [AToMiC Images](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Images-v0.2) |

## Quickstart

**1. Install** with Python 3.10+ and a CUDA GPU.

```bash
git clone https://github.com/taoszhang/MMAgent-R2.git
cd MMAgent-R2
python -m pip install -e ".[all,vllm]" faiss-cpu
```

**2. Prepare InfoSeek.** Download the [validation data](https://github.com/open-vision-language/infoseek) and place `infoseek_val.jsonl`, `infoseek_val_qtype.jsonl` and `infoseek_val_images/` under `data/`. Then download the retrieval data.

```bash
hf download taoszhang/MMAgent-R2-Eval --repo-type dataset --include "eval_data/*" --local-dir data/MMAgent-R2-Eval
hf download taoszhang/MMhops-KB --repo-type dataset --include "text/*" --local-dir data/MMhops-KB
hf download ychenNLP/oven all_wikipedia_images.tar --repo-type dataset --local-dir data/wikipedia_100k
tar -xf data/wikipedia_100k/all_wikipedia_images.tar -C data/wikipedia_100k
```

**3. Start text retrieval** in the first terminal. This example runs retrieval on CPU.

```bash
CUDA_VISIBLE_DEVICES="" python retrieval/text_retrieval_server.py \
  --index_path data/MMhops-KB/text/e5_Flat.index \
  --corpus_path data/MMhops-KB/text/text_corpus.jsonl \
  --host 127.0.0.1 --port 8000
```

**4. Run full inference and evaluation** from the repository root in a second terminal.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_examples.sh infoseek
```

Predictions and scores are saved in `outputs/`. Replace `infoseek` with `mmhops` or `evqa` to switch tasks. For [MMHops](https://huggingface.co/datasets/taoszhang/MMhops) and [E-VQA](https://github.com/google-research/google-research/tree/master/encyclopedic_vqa), see [the run script](scripts/run_examples.sh) for image paths and service ports. E-VQA also requires its own [knowledge base](retrieval/build_text_index.py) and BEM dependencies (`python -m pip install -e ".[bem]"`).

## Citation

If you use MMAgent-R² in your research, please cite our [ECCV 2026 paper](https://doi.org/10.1007/978-3-032-37447-9_11).

```bibtex
@inproceedings{zhang2026mmagentr2,
  title     = {{MMAgent-R$^2$}: Learning to Rerank and Reject for Agentic {mRAG}},
  author    = {Zhang, Tao and Zhang, Ziqi and Ma, Zongyang and Yang, Yuxin and Li, Bing and
               Yuan, Chunfeng and Rong, Kang and Rao, Fengyun and Lyu, Jing and Hu, Weiming},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17038},
  pages     = {192--208},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-37447-9_11}
}
```

## Acknowledgements

Thanks to the [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [EVA-CLIP](https://github.com/baaivision/EVA) and [verl](https://github.com/volcengine/verl) teams and the benchmark authors.

The code is licensed under [Apache 2.0](LICENSE). Our fine-tuning contributions and retrieval indices are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original Qwen components and [other third-party materials](THIRD_PARTY_NOTICES.txt) retain their respective licenses.
