<p align="center" style="border-radius: 10px">
  <img src="assets/icon+name.png" width="80%" alt="logo"/>
</p>

# <div align="center" >Benchmark introduced in <a href="https://arxiv.org/abs/2605.18733">Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory</a><div align="center">

<div align="center">
  <p>
    <a href="https://eddie0521.github.io/">Jinzhuo Liu</a><sup>1</sup>,
    <a href="https://zhangzjn.github.io">Jiangning Zhang</a><sup>1<a href="mailto:186368@zju.edu.cn">✉</a></sup>,
    <a href="https://github.com/Rinke02">Wencan Jiang</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?user=xiK4nFUAAAAJ&hl=zh-CN">Yabiao Wang</a><sup>2</sup>,
    <a href="https://dk-liang.github.io/">Dingkang Liang</a><sup>3</sup>,
    <a href="https://scholar.google.com/citations?user=m3KDreEAAAAJ&hl=en">Zhucun Xue</a><sup>1</sup>,
    <a href="https://yiranran.github.io/">Ran Yi</a><sup>4</sup>,
    <a href="https://person.zju.edu.cn/yongliu">Yong Liu</a><sup>1</sup>
  </p>
  <p>
    <sup>1</sup>Zhejiang University, &nbsp;&nbsp;
    <sup>2</sup>Tencent Youtu Lab, &nbsp;&nbsp;
    <sup>3</sup>Huazhong University of Science and Technology,<br>
    <sup>4</sup>Shanghai Jiao Tong University &nbsp;&nbsp;
    <sup><a href="mailto:186368@zju.edu.cn">✉</a></sup>Corresponding author
  </p>
</div>

<p align="center">
  <a href="https://eddie0521.github.io/projects/iamflow/"><img src="https://img.shields.io/badge/Project-Page-Green"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2605.18733"><img src="https://img.shields.io/static/v1?label=arXiv&message=2605.18733&color=red&logo=arxiv"></a>
  &nbsp;
  <a href="https://huggingface.co/Eddie0521/IAMFlow"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-orange"></a>
</p>

## 📷 Introduction
We introduce [NarraStream-Bench](https://arxiv.org/abs/2605.18733), a benchmark for narrative streaming video
generation that features 324 multi-prompt scripts spanning six dimensions and a three-dimensional
evaluation protocol that integrates both traditional metrics and multimodal large language model-
based assessment. The benchmark is introduced together with [IAMFlow](https://arxiv.org/abs/2605.18733).

## ✨ Highlights

### 1. Overview of NarraStream-Bench

<p align="center">
  <img src="assets/narrastream-bench.png" alt="Overview of NarraStream-Bench" width="100%">
</p>

### 2. Benchmark Comparison

**Comparison of related long-video generation benchmarks.**

| Benchmark | VQ | TC | IC | Prompt Type | Aggregation Strategy | Year |
| --- | --- | --- | --- | --- | --- | --- |
| VBench-Long | ✓ | × | × | Single | Slow-Fast Avg. | 2024 |
| LV-Bench | ✓ | ✓ | × | Single | VDE | 2025 |
| NarrLV | × | ✓ | ✓ | Single | TNA-based QA | 2025 |
| **NarraStream-Bench** | ✓ | ✓ | ✓ | Multi | Narrative-Aware | 2026 |

## 🛠️ Installation
### 1. Install requirements

```
git clone git@github.com:Eddie0521/NarraStream-Bench.git
cd NarraStream-Bench
conda create -n NarraStream-Bench python=3.10
conda activate NarraStream-Bench

# Install a PyTorch build that matches your CUDA/runtime first.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Install a matched torch/torchvision/torchaudio trio. LanguageBind uses lower
bounds, not an older CUDA stack. CPU regression environment: Python 3.12.7,
torch 2.12.0, torchvision 0.27.0 (macOS ARM). The cu128 command above is an
installation example, not a claim of CUDA or full-backbone validation.
Run synthetic tests with `python -m unittest discover -s tests -v`.



### 2. Download checkpoints
Download the metric backbones and auxiliary weights:
``` sh
bash scripts/download_weights.sh
```
By default, checkpoints are saved to ./pretrained and resolved by configs/paths.yaml. Expected checkpoints include CLIP, DINO, RAFT, AMT, VTSS, and LanguageBind video weights.

## 🔑 Usage
### 1. Prepare the api key

NarraStream-Bench uses API-backed MLLM/VLM metrics by default. Set your API key before running the full evaluation:
```
export SILICONFLOW_API_KEY=your_api_key
```

### 2. Prepare the evaluation data
Prepare generated videos and prompts in the following structure:
``` 
your_dataset/
├── prompt.jsonl
└── video/
    ├── sample_0.mp4
    ├── sample_1.mp4
    └── ...
```
Each line follows the six-segment format of `prompt/streambench_324.jsonl`:
```json
{"prompts":["A cyclist stops.","She parks.","She enters a shop.","She buys water.","She returns.","She rides away."]}
```
Use zero-based global IDs in `sample_0.mp4` or `rank2-14-name.mp4` (sample 14,
not rank-local index 14). Mixed schemes, duplicate IDs, gaps and count
mismatches fail. Other names use natural order; use an explicit mapping
when that order is not the prompt order.

Pass `--manifest mapping.jsonl` (one object per line) or a JSON array.
Each object has integer `sample_id`, `video_path` relative to the video directory,
`prompt_hash` and optionally five strictly increasing zero-based `switch_frames`
(first frame of the next event in the source video). Compute the hash as
`hashlib.sha256(json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()`.
The mapping must cover the video directory exactly. `--allow-partial` is
diagnostic only: indexed missing samples can be skipped and unpaired tail
segments are trimmed. Reprocess old eval files to supply expected counts.


### 3. Run the command
```sh
bash scripts/run_narrastream_bench.sh \
  --run-name my_eval \
  --video-dir your_dataset/video \
  --prompts prompt/streambench_324.jsonl \
  --gpu-id 0
```
### 4. See the output
Results are saved under `runs/<run-name>/` by default:
```
runs/<run-name>/
├── processed/
│   ├── eval_data.json
│   ├── .preprocess_signature
│   └── sample_*/
│       ├── seg_0.mp4
│       ├── seg_1.mp4
│       └── ...
└── results/
    ├── results_latest.json
    ├── results_YYYYMMDD_HHMMSS.json
    ├── steps/
    ├── raw_metrics/
    └── artifacts/
```
The main files to inspect are:
- results_latest.json: updated at start, metric boundaries and completion even without `--resume`. Resume reuses only matching inputs and settings; segments and videos are fingerprinted by resolved path, size and nanosecond mtime. Use a new run when preserving those attributes while replacing files.
- steps/: per-metric checkpoints (disable via Python CLI `--no-step-snapshots`); only the latest snapshot is used by default for resume.
- results_YYYYMMDD_HHMMSS.json: final timestamped result file.
- processed/eval_data.json: preprocessed segment metadata.

Only a completed non-diagnostic run with all eleven nonempty metrics and no
failed samples gets a total. Inspect `aggregated.metric_coverage` for valid,
omitted and failed sample counts and failure rates. CAC/CLC may omit samples
without eligible comparisons. EG counts a failed segment against its whole
sample; an explicitly empty entity list is neutral (0.5). EG uses percentages
by default; `legacy_fraction: true` selects fractional EG scores. VLM live
responses require structured JSON; scalar responses are only migrated from
caches tagged `parse_mode: legacy_score`.

### Protocol controls

The shell and evaluation CLI accept `--vlm-model` (visual scoring),
`--mllm-model` (CAC/CLC) and `--planner-model` (weights and default entity
extraction). Set endpoints under `services` in YAML. Results list the active
models and endpoints in `judge_channels`. Chinese templates live in
`utils/{prompt_weight_planner,mllm_utils,entity_extraction,vlm_score_utils}.py`
and `metrics/instruction/entity_grounding.py` under `narrastream_bench/`.
Keep the language and model configuration fixed across comparisons.
The planner requires JSON integers 1–100; its cache records actual attempts
and retries. The application owns retries (no hidden SDK retries). Exhaustion
is an error, not permission to silently replace planned weights with a mean.

Under `aggregation.metrics`, report v1 defaults separately from optional
v2 sensitivity runs; these are independent settings, not a global preset:

| Metric | v1 default | Sensitivity setting |
|---|---|---|
| conditional_adjacent | `feature_mode: mean`, average DINO features at unique indices 0, n//4, n//2, 3n//4, n-1 | `medoid`: cosine medoid over unique rounded p(n−1), p=0.1,0.3,0.5,0.7,0.9 |
| conditional_longrange | `empty_group_policy: fallback_all`, compare first segment to remaining segments on empty groups; log count | `omit`: exclude empty groups |
| boundary_smoothness | `boundary_mode: fixed`, 10-second preprocessing slices | `switch`: use manifest cuts on source frames for BS only; run separately for each curve |

VTSS test sampling uses `vtss.seed: 0`. For N frames let q=N//4. Clip i
(0–3) uses (iq + offset[i] + 2j) mod N for j=0–31. Offset is zero for
q≤64; otherwise draw four integers in [0,q−64) from NumPy default_rng(seed).
A separate seeded torch generator samples spatial crops. The VTSS artifact
records [clip, grid row, grid column, top, left] for each crop with metric
caching enabled. This fixes randomness, not historical unseeded coordinates.

See [NOTICE](NOTICE) for component terms, especially **AMT: CC BY-NC 4.0**.

## 🌟 Citation
Please leave us a star 🌟 and cite our paper if you find our work helpful.

```
@misc{liu2026advancingnarrativelongvideo,
      title={Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory}, 
      author={Jinzhuo Liu and Jiangning Zhang and Wencan Jiang and Yabiao Wang and Dingkang Liang and Zhucun Xue and Ran Yi and Yong Liu},
      year={2026},
      eprint={2605.18733},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.18733}, 
}
```
