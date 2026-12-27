"""Dataset discovery and normalization under ARAFACTFLOW_DATA_ROOT (default ./data)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_ROOT,
    DATASET_NAMES,
    EXPECTED_COUNTS,
    LABEL_FAKE,
    LABEL_REAL,
    SPLIT_RATIOS,
    SPLIT_SEED,
)

TEXT_CANDIDATES = (
    "text",
    "tweet",
    "claim",
    "sentence",
    "content",
    "post",
    "arabic_text",
    "full_text",
    "headline",
    "news",
    "sents",
)
LABEL_CANDIDATES = (
    "label",
    "labels",
    "class",
    "veracity",
    "category",
    "target",
    "y",
    "annotation",
    "false_information",
    "q2_label",
    "rumor_label",
)


def _norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", c.lower())


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    norm_map = {_norm_col(c): c for c in columns}
    for cand in candidates:
        key = _norm_col(cand)
        if key in norm_map:
            return norm_map[key]
    # partial contains
    for cand in candidates:
        for c in columns:
            if _norm_col(cand) in _norm_col(c) or _norm_col(c) in _norm_col(cand):
                return c
    return None


def _read_any(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception:
                continue
        return pd.read_csv(path)
    if suf in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t", encoding="utf-8")
    if suf == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            records = []
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            return pd.DataFrame(records)
    if suf == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return pd.DataFrame(records)
    if suf in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suf == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def discover_dataset_files(root: Path | None = None) -> dict[str, list[Path]]:
    """Map dataset keys to candidate files under DATA_ROOT."""
    root = Path(root or DATA_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {root}")

    patterns = {
        "infodemic": re.compile(r"infodemic|arcovid.?19.?infodemic|covid.?infodemic", re.I),
        "rumors": re.compile(r"rumor|arcov19.?rumor|arcov.?19.?rumor", re.I),
        "ans": re.compile(r"(^|[^a-z])ans([^a-z]|$)|arabic.?news.?stance|news.?stance", re.I),
    }
    found: dict[str, list[Path]] = {k: [] for k in patterns}
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".tsv", ".txt", ".json", ".jsonl", ".xlsx", ".xls", ".parquet"}
    ]
    for p in files:
        blob = str(p).replace("\\", "/")
        for key, pat in patterns.items():
            if pat.search(blob) or pat.search(p.name):
                found[key].append(p)
    return found


def _map_label(raw: Any, dataset: str) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().lower()
    if dataset == "infodemic":
        # yes → Fake, no → Real
        if s in {"yes", "y", "1", "true", "fake", "false_information", "misleading"}:
            # careful: "true" on infodemic is uncommon; prefer yes/no
            if s in {"yes", "y", "fake", "false_information", "misleading"}:
                return LABEL_FAKE
        if s in {"no", "n", "0", "real", "false"}:
            # "false" as answer to "contains false info?" would be Real
            if s in {"no", "n", "real"}:
                return LABEL_REAL
            if s == "0":
                return LABEL_REAL
            if s == "false":
                return LABEL_REAL
        if s == "yes":
            return LABEL_FAKE
        if s in {"1", "true"} and s == "1":
            return LABEL_FAKE
        # numeric encodings sometimes 1=false info
        if s == "1":
            return LABEL_FAKE
        if s == "0":
            return LABEL_REAL
        if "yes" in s:
            return LABEL_FAKE
        if "no" in s:
            return LABEL_REAL
    elif dataset == "rumors":
        # true → Real, false → Fake
        if s in {"true", "real", "t", "1"}:
            return LABEL_REAL
        if s in {"false", "fake", "f", "0"}:
            return LABEL_FAKE
    elif dataset == "ans":
        # 0 → Real, 1 → Fake
        if s in {"0", "real", "true"}:
            return LABEL_REAL
        if s in {"1", "fake", "false"}:
            return LABEL_FAKE
        try:
            v = int(float(s))
            if v == 0:
                return LABEL_REAL
            if v == 1:
                return LABEL_FAKE
        except Exception:
            pass
    # generic fallback
    if s in {"real", "true"}:
        return LABEL_REAL
    if s in {"fake", "false"}:
        return LABEL_FAKE
    return None


def _infodemic_map_label(raw: Any) -> str | None:
    """Map Infodemic 'contains false information?' yes→Fake, no→Real."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().lower()
    if s in {"yes", "y"}:
        return LABEL_FAKE
    if s in {"no", "n"}:
        return LABEL_REAL
    # some releases use binary ints where 1=yes(false info)
    try:
        v = int(float(s))
        if v == 1:
            return LABEL_FAKE
        if v == 0:
            return LABEL_REAL
    except Exception:
        pass
    if s in {"fake", "false_information", "misleading"}:
        return LABEL_FAKE
    if s in {"real"}:
        return LABEL_REAL
    return None


def _rumors_map_label(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().lower()
    if s in {"true", "real", "t"}:
        return LABEL_REAL
    if s in {"false", "fake", "f"}:
        return LABEL_FAKE
    try:
        v = int(float(s))
        # uncommon; prefer string labels
        if v == 1:
            return LABEL_REAL
        if v == 0:
            return LABEL_FAKE
    except Exception:
        pass
    return None


def _ans_map_label(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().lower()
    if s in {"0", "real"}:
        return LABEL_REAL
    if s in {"1", "fake"}:
        return LABEL_FAKE
    try:
        v = int(float(s))
        if v == 0:
            return LABEL_REAL
        if v == 1:
            return LABEL_FAKE
    except Exception:
        pass
    return None


MAPPERS = {
    "infodemic": _infodemic_map_label,
    "rumors": _rumors_map_label,
    "ans": _ans_map_label,
}


def normalize_dataframe(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cols = list(df.columns.astype(str))
    text_col = _find_column(cols, TEXT_CANDIDATES)
    label_col = _find_column(cols, LABEL_CANDIDATES)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not detect text/label columns for {dataset}. "
            f"Columns={cols}. text_col={text_col}, label_col={label_col}"
        )
    mapper = MAPPERS[dataset]
    out = pd.DataFrame(
        {
            "id": df.index.astype(str),
            "text": df[text_col].astype(str),
            "label_raw": df[label_col],
        }
    )
    out["label"] = out["label_raw"].map(mapper)
    dropped = out["label"].isna().sum()
    out = out.dropna(subset=["label", "text"]).copy()
    out = out[out["text"].str.strip().astype(bool)].copy()
    out["label"] = out["label"].astype(str)
    out = out.reset_index(drop=True)
    out["id"] = out.index.astype(str)
    out.attrs["text_col"] = text_col
    out.attrs["label_col"] = label_col
    out.attrs["dropped_unmapped"] = int(dropped)
    return out[["id", "text", "label"]]


def _pick_best_file(paths: list[Path], dataset: str) -> Path:
    if not paths:
        raise FileNotFoundError(f"No files discovered for dataset '{dataset}' under {DATA_ROOT}")
    # Prefer larger csv/json
    def score(p: Path) -> tuple:
        return (p.suffix.lower() in {".csv", ".json", ".jsonl", ".tsv"}, p.stat().st_size)

    return sorted(paths, key=score, reverse=True)[0]


def load_dataset(dataset: str, root: Path | None = None) -> pd.DataFrame:
    """Load and normalize one dataset: infodemic | rumors | ans."""
    dataset = dataset.lower()
    if dataset not in EXPECTED_COUNTS:
        raise ValueError(f"Unknown dataset: {dataset}")
    discovered = discover_dataset_files(root)
    path = _pick_best_file(discovered[dataset], dataset)
    df_raw = _read_any(path)
    df = normalize_dataframe(df_raw, dataset)
    df.attrs["source_path"] = str(path)
    return df


def load_all_datasets(root: Path | None = None) -> dict[str, pd.DataFrame]:
    return {name: load_dataset(name, root=root) for name in DATASET_NAMES}


def split_dataset(
    df: pd.DataFrame,
    name: str = "",
    seed: int = SPLIT_SEED,
) -> dict[str, pd.DataFrame]:
    """Stratified 70/10/20 train/val/test split with seed 42 (Sec 4.1).

    Rows are individual tweets/claims, so ArCOV19-Rumors is split at the tweet level.
    """
    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    train_val, test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        stratify=df["label"] if df["label"].nunique() > 1 else None,
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val["label"] if train_val["label"].nunique() > 1 else None,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def split_infodemic(df: pd.DataFrame, seed: int = SPLIT_SEED) -> dict[str, pd.DataFrame]:
    return split_dataset(df, "infodemic", seed=seed)


def split_all(datasets: dict[str, pd.DataFrame], seed: int = SPLIT_SEED) -> dict[str, dict[str, pd.DataFrame]]:
    return {name: split_dataset(df, name, seed=seed) for name, df in datasets.items()}


def summarize_labels(df: pd.DataFrame) -> dict[str, int]:
    vc = df["label"].value_counts().to_dict()
    return {
        "real": int(vc.get(LABEL_REAL, 0)),
        "fake": int(vc.get(LABEL_FAKE, 0)),
        "total": int(len(df)),
    }


def assert_table2_counts(datasets: dict[str, pd.DataFrame], tol: int = 50) -> dict[str, dict]:
    """Compare loaded counts to Table 2 (allow small tolerance for filtering)."""
    report = {}
    for name, df in datasets.items():
        got = summarize_labels(df)
        exp = EXPECTED_COUNTS[name]
        report[name] = {
            "expected": exp,
            "got": got,
            "source": df.attrs.get("source_path"),
            "ok": abs(got["total"] - exp["total"]) <= tol,
        }
    return report


def list_data_tree(root: Path | None = None, max_entries: int = 200) -> list[str]:
    root = Path(root or DATA_ROOT)
    if not root.exists():
        return [f"MISSING: {root}"]
    out = []
    for i, p in enumerate(sorted(root.rglob("*"))):
        if i >= max_entries:
            out.append("...")
            break
        out.append(str(p))
    return out
