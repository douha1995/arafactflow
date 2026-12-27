"""LoRA fine-tuning (Table 4) on a dataset's 70% train split, checkpoint selected on its 10% val split.

Infodemic adapters give the Fine-Tuned / transfer rows of Tables 5–7; Rumors and ANS
adapters give the in-domain rows of Tables 6.b / 7.b.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .config import (
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    BNB_DOUBLE_QUANT,
    LORA_ALPHA,
    LORA_BIAS,
    LORA_DIR,
    LORA_DROPOUT,
    LORA_EPOCHS,
    LORA_GRAD_ACCUM,
    LORA_LR,
    LORA_BATCH_SIZE,
    LORA_MAX_SEQ_LEN,
    LORA_R,
    LORA_TARGET_MODULES,
    LORA_WARMUP_RATIO,
    MODEL_IDS,
    ensure_dirs,
    get_hf_token,
)
from .prompts import format_lora_example


def _dtype():
    return torch.float16 if BNB_4BIT_COMPUTE_DTYPE.lower() in {"float16", "fp16"} else torch.bfloat16


def build_lora_dataset(df: pd.DataFrame, tokenizer, max_length: int = LORA_MAX_SEQ_LEN) -> Dataset:
    texts = [
        format_lora_example(row["text"], row["label"])
        for _, row in df.iterrows()
    ]

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    ds = Dataset.from_dict({"text": texts})
    ds = ds.map(tokenize, batched=True, remove_columns=["text"])
    return ds


def train_lora(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path | None = None,
    train_dataset: str = "infodemic",
) -> Path:
    """
    Fine-tune with Table 4 hyperparameters.
    Selects best checkpoint by validation loss.
    """
    ensure_dirs()
    if model_key not in MODEL_IDS:
        raise ValueError(model_key)
    model_id = MODEL_IDS[model_key]
    out = Path(output_dir or (LORA_DIR / train_dataset / model_key))
    out.mkdir(parents=True, exist_ok=True)

    token = get_hf_token()
    tok_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = {}
    if token:
        tok_kwargs["token"] = token
        model_kwargs["token"] = token

    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_compute_dtype=_dtype(),
        bnb_4bit_use_double_quant=BNB_DOUBLE_QUANT,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        **model_kwargs,
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGET_MODULES),
        bias=LORA_BIAS,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    train_ds = build_lora_dataset(train_df, tokenizer)
    val_ds = build_lora_dataset(val_df, tokenizer)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=LORA_EPOCHS,
        per_device_train_batch_size=LORA_BATCH_SIZE,
        per_device_eval_batch_size=LORA_BATCH_SIZE,
        gradient_accumulation_steps=LORA_GRAD_ACCUM,
        learning_rate=LORA_LR,
        warmup_ratio=LORA_WARMUP_RATIO,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        report_to=[],
        save_total_limit=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer.train()
    best_dir = out / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)

    meta = {
        "model_key": model_key,
        "model_id": model_id,
        "train_dataset": train_dataset,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": list(LORA_TARGET_MODULES),
            "bias": LORA_BIAS,
            "lr": LORA_LR,
            "batch_size": LORA_BATCH_SIZE,
            "grad_accum": LORA_GRAD_ACCUM,
            "epochs": LORA_EPOCHS,
            "max_seq_len": LORA_MAX_SEQ_LEN,
            "warmup_ratio": LORA_WARMUP_RATIO,
        },
        "n_train": len(train_df),
        "n_val": len(val_df),
    }
    with (out / "train_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_dir
