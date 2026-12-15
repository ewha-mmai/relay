# ReLay: Depth-wise Modality Token Reallocation for Efficient OmniLLMs

Saebom Yoon*, Myungjin Lee*, Soo-Whan Chung, Jiyoung Lee†

*Equal contribution · †Corresponding author

![Paper: arXiv coming soon](https://img.shields.io/badge/Paper-arXiv%20coming%20soon-b31b1b)
[![Project Page](https://img.shields.io/badge/Project-Page-2563eb)](http://mmai.ewha.ac.kr/relay)

This repository contains the official implementation of **ReLay**.

<p align="center">
  <a href="assets/teaser.pdf">
    <img src="assets/teaser.png" alt="ReLay teaser" width="600">
  </a>
</p>

<p align="center">
  <a href="#overview"><strong>Overview</strong></a>
  &nbsp; · &nbsp;
  <a href="#installation"><strong>Installation</strong></a>
  &nbsp; · &nbsp;
  <a href="#data-preparation"><strong>Data preparation</strong></a>
  &nbsp; · &nbsp;
  <a href="#evaluation"><strong>Evaluation</strong></a>
  &nbsp; · &nbsp;
  <a href="#repository-structure"><strong>Repository structure</strong></a>
</p>

<a id="overview"></a>

## Overview

ReLay is a training-free method that keeps the audio–video budget split revisable throughout the LLM. It keeps audio dense in shallow layers and carries deferred video candidates through summary tokens, from which their states are restored at ℓ₁ for query-aware selection. At subsequent reduction layers ℓ₂ and ℓ₃, it recomputes the audio–video split for each input using cross-modal attention normalized by layer-wise calibration statistics.

[![ReLay framework](assets/framework.png)](assets/framework.pdf)


<a id="supported-models-and-benchmarks"></a>

## Supported models and benchmarks

| Model | Launcher | Configuration |
| --- | --- | --- |
| Qwen2.5-Omni-7B | [scripts/run_7b.sh](scripts/run_7b.sh) | [config_qwen25_7b.yaml](relay/yaml/config_qwen25_7b.yaml) |
| Qwen3-Omni-30B-A3B | [scripts/run_30b.sh](scripts/run_30b.sh) | [config_qwen3_30b.yaml](relay/yaml/config_qwen3_30b.yaml) |
| OmniVinci-9B | [scripts/run_9b.sh](scripts/run_9b.sh) | [config_omnivinci_9b.yaml](relay/yaml/config_omnivinci_9b.yaml) |

<a id="installation"></a>

## Installation

Run commands from the ReLay repository root in the environment that will execute evaluation.

The dependency manifest targets a Python 3.12.13 environment with the following pinned stack:

| Component | Version |
| --- | --- |
| PyTorch | `2.10.0+cu129` |
| Torchvision / Torchaudio | `0.25.0+cu129` / `2.10.0+cu129` |
| Transformers | `4.57.6` |
| FlashAttention | `2.8.3` |

See [requirements.txt](requirements.txt) for the complete dependency list.

```bash
bash scripts/base/setup.sh
```

The setup script installs PyTorch and build tools before FlashAttention, includes native OmniVinci dependencies, and installs the bundled `lmms-eval` in editable mode.


<a id="data-preparation"></a>

## Data preparation

Download benchmark annotations and media from the respective dataset providers:

- AVUT: [AVUTBenchmark](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark).
- WorldSense: [WorldSense](https://huggingface.co/datasets/lmms-lab/WorldSense).
- OmniVideoBench: [OmniVideoBench](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench).

The evaluation runner consumes prepared JSONL files:

```text
data/
├── avut_human.jsonl
├── worldsense.jsonl
└── omnivideobench.jsonl
```

Convert local annotations using the benchmark's expected fields, including `video_path` and a one-letter `answer`. The converter accepts JSON arrays, JSONL, or local Hugging Face Arrow files; it does not download data.

```bash
python -m evaluation.prepare_data \
  --task worldsense \
  --annotations /path/to/worldsense_annotations.json \
  --video-root /path/to/worldsense_videos \
  --output data/worldsense.jsonl
```

Repeat for `avut_human` and `omnivideobench` with their corresponding annotations. Use `--relative-video-paths` to store media paths relative to the output JSONL. Use `--data /path/to/prepared_jsonls` during evaluation if the files are stored elsewhere.

<a id="evaluation"></a>

## Evaluation

### Precomputed budget targets

Precomputed target TFLOPs are provided in `configs/budget_targets/` for all supported model, retention, and benchmark combinations. The fixed-budget solver loads these targets during evaluation; no target measurement or generation step is required.

The release includes 27 target files covering 7B, 9B, and 30B; R25, R15, and R10; and AVUT, WorldSense, and OmniVideoBench. Keep these files in their supplied locations when running evaluation.

### Quick start without an encoder cache

Omit `--encoder-cache` to run online encoding. A one-document run is useful for checking the environment and paths before launching a full evaluation:

```bash
bash scripts/run_7b.sh \
  --gpu 0 --ratios 25 --tasks worldsense \
  --model-path /path/to/Qwen2.5-Omni-7B \
  --local-files-only --limit 1 \
  --output outputs/qwen25_7b_smoke
```

`--limit` runs are partial checks and must not be reported as full benchmark results. Online encoding and existing-cache paths are supported by the code; verify the selected model/path in your environment before a full run.

### Full evaluation with an existing encoder cache

Replace model and cache placeholders with your local paths. The following commands run all three profiles on all three benchmarks.

```bash
# Qwen2.5-Omni-7B
bash scripts/run_7b.sh --gpu 0,1 --ratios 25 15 10 \
  --tasks avut_human worldsense omnivideobench \
  --model-path /path/to/Qwen2.5-Omni-7B \
  --local-files-only \
  --encoder-cache /path/to/shared_encoder_cache_v1/7b \
  --encoder-cache-mode read \
  --output outputs/qwen25_7b

# Qwen3-Omni-30B-A3B
bash scripts/run_30b.sh --gpu 0,1 --ratios 25 15 10 \
  --tasks avut_human worldsense omnivideobench \
  --model-path /path/to/Qwen3-Omni-30B-A3B-Instruct \
  --local-files-only \
  --encoder-cache /path/to/shared_encoder_cache_v1/30b \
  --encoder-cache-mode read \
  --output outputs/qwen3_30b

# OmniVinci-9B
bash scripts/run_9b.sh --gpu 0,1 --ratios 25 15 10 \
  --tasks avut_human worldsense omnivideobench \
  --model-path /path/to/omnivinci \
  --local-files-only \
  --encoder-cache /path/to/omnivinci_common_cache_v1 \
  --encoder-cache-mode read \
  --output outputs/omnivinci_9b
```

The Qwen and OmniVinci caches have different formats and are not interchangeable. These commands assume compatible caches already exist; dataset preparation does not generate encoder features. Through these launchers, 30B and 9B existing caches require `read` mode; 7B additionally supports `readwrite` and `verify`.

<a id="repository-structure"></a>

## Repository structure

```text
ReLay/
├── assets/                 # Method figures
├── configs/                # Priors, cost targets, and execution profiles
├── evaluation/             # Data preparation, model wrappers, scoring, results
├── models/
│   ├── backbones/          # Local model implementations
│   └── encoders/           # Encoder score and metadata extraction
├── relay/
│   ├── budget/             # Fixed-budget solver and FLOPs calculations
│   ├── cache/              # Encoder and embedding caches
│   ├── compression/        # Initial selection, summaries, and A/V allocation
│   ├── optimizations/      # Runtime acceleration helpers
│   ├── preprocessing/      # Media decoding and input provenance
│   ├── runtime/            # Per-model adapters and decoder execution
│   └── yaml/               # Model/profile configurations
├── scripts/
│   ├── base/               # Dependency setup and shared evaluation launcher
│   └── run_{7b,9b,30b}.sh   # Model-specific launchers
└── third_party/            # Bundled upstream media utilities
```

<a id="license"></a>

## License

The ReLay code is released under the [Apache License 2.0](LICENSE).

See [NOTICE](NOTICE) for attribution and [`third-party-license/`](third-party-license/)
for their license texts. Third-party components retain their original licenses.

Model weights and benchmark datasets remain subject to the terms of their
respective providers.

<a id="acknowledgement"></a>

## Acknowledgement

This project references the implementation of [SEATS](https://github.com/xxayt/SEATS/).

We thank the authors for making their code publicly available.


