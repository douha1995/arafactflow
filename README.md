# AraFactFlow

Reproduction of **AraFactFlow**: a training-free multi-stage retrieval-augmented workflow for Arabic fact verification. Runs on any Linux machine with an NVIDIA GPU.

## Package layout

```
arafactflow/
  config.py          # paper-locked constants (n=10, K=3, tau=0.75, LoRA Table 4, ...), .env loading
  prompts.py         # verbatim Table 1 prompts + fallback
  data.py            # load/normalize Infodemic, Rumors, ANS
  search.py          # Serper client + disk cache
  embeddings.py      # AraBERT / MARBERT cosine ranking
  llm.py             # 4-bit NF4 instruct backends
  pipeline.py        # Algorithm 1 + ablation modes
  train_lora.py      # Infodemic LoRA (Table 4)
  metrics.py         # Fake-positive P/R/F1/Acc, CIs, trivial baselines
  evaluate.py        # experiment runners E0-E11
  export_manual.py   # Sec 4.4 / 4.6 annotation exports
  run.py             # command-line runner
notebooks/
  AraFactFlow.ipynb
```

## Setup

Requirements: Linux, NVIDIA GPU with at least 16 GB memory (the paper used a Tesla P100 with 4-bit NF4), CUDA drivers, Python 3.10+, roughly 60 GB of disk for the three model downloads.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or: pip install -e .

mkdir -p data                            # copy the three datasets here (any sub-folder layout)
cp .env.example .env                     # then edit .env and set SERPER_API_KEY
python -m arafactflow.run check          # verifies GPU, key, datasets, Table 2 counts
```

## Configuration

Precedence: CLI flag, then shell environment, then `.env`, then defaults.

| Variable | Default | Purpose |
|---|---|---|
| `SERPER_API_KEY` | none (required) | Serper Google Search key |
| `HF_TOKEN` | none | Hugging Face token for gated downloads |
| `ARAFACTFLOW_DATA_ROOT` | `./data` | folder holding the datasets (searched recursively) |
| `ARAFACTFLOW_WORKING_DIR` | `./working` | cache, results, adapters, exports, logs |
| `HF_HOME` | Hugging Face default | model download location |

CLI flags `--data-root`, `--working-dir` and `--env-file` override these.

## Running experiments

```bash
python -m arafactflow.run prefetch --backbones silma     # cache Serper results once
python -m arafactflow.run e1 --backbones silma           # Tables 5-7 (prompt-only + AraFactFlow)
python -m arafactflow.run e2 --backbones silma           # LoRA training + transfer
python -m arafactflow.run all --backbones silma          # everything, in order
python -m arafactflow.run tables                         # print aggregated tables
```

Use `tmux` or `nohup` for long runs, and run one backbone per invocation to keep GPU memory free. Interrupted runs resume from the JSONL files already written. Each run writes a timestamped log to `<working dir>/logs/`. The notebook `notebooks/AraFactFlow.ipynb` exposes the same runners with on/off flags.

| Command | Paper |
|---|---|
| `check` | environment, dataset and Table 2 sanity check |
| `prefetch` | cache restructured and raw queries |
| `e0` | Sec 4.5 hyperparameter grid (`--max-samples` for smoke tests) |
| `e1` | Tables 5-7 prompt-only + AraFactFlow |
| `e2` | LoRA + transfer (`--skip-train` reuses adapters) |
| `e3` | Table 8 stability (4 seeds) |
| `e4e5` | Tables 9-10 ablations |
| `e7` | Table 11 AraBERT vs MARBERT |
| `e8e9` | Table 12 cost, live search (`--cost-n`, paper uses 100) |
| `e10e11` | Sec 4.4 / 4.6 manual annotation exports |
| `tables` | aggregate paper-style tables |
| `all` | prefetch, e1, e2, e3, e4e5, e7, e8e9, e10e11, tables |

## Paper defaults

| Setting | Value |
|---|---|
| Serper | `gl=eg`, `hl=ar`, organic only, `n=10` |
| Evidence | AraBERT cosine, `K=3`, `tau=0.75` |
| Split | Infodemic 70/10/20, seed 42 |
| Models | ALLaM-7B, SILMA-9B, Fanar-1-9B (4-bit NF4) |
| Labels | Fake = positive class |

## Outputs

Under `./working/` (or `ARAFACTFLOW_WORKING_DIR`): `cache/search/` (Serper results), `results/` (predictions and tables), `lora_adapters/`, `manual_exports/`, `logs/`. The manuscript, datasets, search cache and `.env` are excluded from git by `.gitignore`.
