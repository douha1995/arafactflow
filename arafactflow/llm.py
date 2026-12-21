"""4-bit NF4 LLM wrapper for Arabic instruct models."""

from __future__ import annotations

import gc
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import (
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    BNB_DOUBLE_QUANT,
    LOAD_IN_4BIT,
    MAIN_DO_SAMPLE,
    MAX_NEW_TOKENS_LABEL,
    MAX_NEW_TOKENS_RESTRUCTURE,
    MODEL_IDS,
    STABILITY_DO_SAMPLE,
    STABILITY_TEMPERATURE,
    get_hf_token,
)
from .prompts import clean_restructured_claim, parse_veracity_label


def _dtype_from_name(name: str):
    name = name.lower()
    if name in {"float16", "fp16"}:
        return torch.float16
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    return torch.float16


class LLMBackend:
    def __init__(
        self,
        model_key: str,
        load_in_4bit: bool = LOAD_IN_4BIT,
        adapter_path: str | None = None,
    ):
        if model_key not in MODEL_IDS:
            raise ValueError(f"Unknown model_key={model_key}; choose from {list(MODEL_IDS)}")
        self.model_key = model_key
        self.model_id = MODEL_IDS[model_key]
        self.adapter_path = adapter_path
        self.tokenizer = None
        self.model = None
        self.load_in_4bit = load_in_4bit
        self._load()

    def _load(self) -> None:
        token = get_hf_token()
        tok_kwargs: dict[str, Any] = {}
        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        if token:
            tok_kwargs["token"] = token
            model_kwargs["token"] = token

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.load_in_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
                bnb_4bit_compute_dtype=_dtype_from_name(BNB_4BIT_COMPUTE_DTYPE),
                bnb_4bit_use_double_quant=BNB_DOUBLE_QUANT,
            )
            model_kwargs["quantization_config"] = bnb
        else:
            model_kwargs["torch_dtype"] = _dtype_from_name(BNB_4BIT_COMPUTE_DTYPE)

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
        self.model.eval()

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _apply_chat(self, user_prompt: str) -> str:
        messages = [{"role": "user", "content": user_prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                return user_prompt
        return user_prompt

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = MAIN_DO_SAMPLE,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        text = self._apply_chat(prompt)
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-5)

        outputs = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = outputs[0][input_len:]
        out_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "text": out_text,
            "input_tokens": input_len,
            "output_tokens": int(gen_ids.shape[-1]),
        }

    def restructure_claim(
        self,
        prompt: str,
        do_sample: bool = MAIN_DO_SAMPLE,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        result = self.generate(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS_RESTRUCTURE,
            do_sample=do_sample,
            temperature=temperature,
            seed=seed,
        )
        result["claim"] = clean_restructured_claim(result["text"])
        return result

    def predict_label(
        self,
        prompt: str,
        do_sample: bool = MAIN_DO_SAMPLE,
        temperature: float = 1.0,
        seed: int | None = None,
        retry: bool = True,
    ) -> dict[str, Any]:
        result = self.generate(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS_LABEL,
            do_sample=do_sample,
            temperature=temperature,
            seed=seed,
        )
        label = parse_veracity_label(result["text"])
        if label is None and retry:
            retry_prompt = prompt + "\nReturn exactly one word: Real or Fake.\nLabel:"
            result2 = self.generate(
                retry_prompt,
                max_new_tokens=MAX_NEW_TOKENS_LABEL,
                do_sample=False,
                seed=seed,
            )
            label = parse_veracity_label(result2["text"])
            result["retry_text"] = result2["text"]
            result["input_tokens"] += result2["input_tokens"]
            result["output_tokens"] += result2["output_tokens"]
        result["label"] = label
        return result


def stability_gen_kwargs(seed: int) -> dict[str, Any]:
    return {
        "do_sample": STABILITY_DO_SAMPLE,
        "temperature": STABILITY_TEMPERATURE,
        "seed": seed,
    }
