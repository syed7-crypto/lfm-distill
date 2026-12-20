"""Colab T4 script: exact token filter, 16-bit LoRA (fresh base), adapter save & Q4_K_M GGUF export.

Trains LiquidAI/LFM2.5-1.2B-Instruct fresh from base on train_v2.jsonl using:
- Exact tokenizer length filtering (<= 2048 tokens)
- Final-assistant-turn-only loss masking (masking system, user, prior assistant, and tool turns)
- 16-bit LoRA (r=16, alpha=16, 3 epochs, cosine LR 2e-4, effective batch size 16)
- Unmerged LoRA adapter save prior to Q4_K_M GGUF quantization
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import torch
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct"
INPUT_JSONL = Path("/content/train_v2.jsonl")
FIT_JSONL = Path("/content/train_v2_fit.jsonl")
OUTPUT_DIR = Path("/content/checkpoints_v2")
ADAPTER_DIR = Path("/content/lfm-distill-v2-lora")
GGUF_DIR = Path("/content/lfm-distill-v2-gguf")

MAX_SEQ_LENGTH = 2048
BATCH_SIZE = 2              # Effective batch size = BATCH_SIZE * GRAD_ACCUM = 16
GRAD_ACCUM = 8
EPOCHS = 3
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
SEED = 42

LORA_R = 16
LORA_ALPHA = 16
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Switch Colab runtime to T4 GPU first.")
    if not INPUT_JSONL.exists():
        raise FileNotFoundError(f"Upload train_v2.jsonl to {INPUT_JSONL} before running.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={use_bf16} | fp16={not use_bf16}")

    # -----------------------------------------------------------------------
    # 1. Load fresh base model + tokenizer (16-bit LoRA)
    # -----------------------------------------------------------------------
    print(f"\nLoading base model: {MODEL_ID} (max_seq_length={MAX_SEQ_LENGTH}, 16-bit LoRA)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,           # Auto-selects float16 on T4, bfloat16 on Ampere+
        load_in_4bit=False,   # 16-bit LoRA (not QLoRA)
        load_in_8bit=False,
        full_finetuning=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(
        f"bos_token={tokenizer.bos_token!r} | eos_token={tokenizer.eos_token!r} | "
        f"pad_token={tokenizer.pad_token!r}"
    )

    # -----------------------------------------------------------------------
    # 2. Exact token filter + final-assistant-turn-only label masking
    # -----------------------------------------------------------------------
    raw_rows = [
        json.loads(line)
        for line in INPUT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    lengths: list[int] = []
    kept_raw_rows: list[dict] = []
    tokenized_records: list[dict] = []
    dropped_over_limit = 0
    dropped_bad_format = 0
    sample_single: dict | None = None
    sample_multi: dict | None = None

    for row in raw_rows:
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            dropped_bad_format += 1
            continue

        # Render with add_special_tokens=False so BOS from chat_template is never doubled.
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        if not full_text.startswith(prompt_text):
            raise ValueError(
                "Chat template full_text does not start with prompt_text; "
                f"check template handling for roles={[m.get('role') for m in msgs]}"
            )

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            input_ids = full_ids
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        else:
            # Handle any BPE merge right across the prompt/completion boundary.
            completion_text = full_text[len(prompt_text) :]
            comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
            input_ids = prompt_ids + comp_ids
            labels = [-100] * len(prompt_ids) + comp_ids

        n_tok = len(input_ids)
        lengths.append(n_tok)

        if n_tok > MAX_SEQ_LENGTH:
            dropped_over_limit += 1
            continue
        if not any(label != -100 for label in labels):
            dropped_bad_format += 1
            continue

        record = {
            "input_ids": input_ids,
            "attention_mask": [1] * n_tok,
            "labels": labels,
        }
        kept_raw_rows.append(row)
        tokenized_records.append(record)

        is_multi = any(m.get("role") == "tool" for m in msgs)
        if not is_multi and sample_single is None:
            sample_single = {
                "roles": [m["role"] for m in msgs],
                "prompt_tail": prompt_text[-140:],
                "labels": labels,
            }
        elif is_multi and sample_multi is None:
            sample_multi = {
                "roles": [m["role"] for m in msgs],
                "prompt_tail": prompt_text[-220:],
                "labels": labels,
            }

    if not tokenized_records:
        raise RuntimeError("No training rows remained after token filtering!")

    lengths.sort()
    n_all = len(lengths)
    print(
        f"\nToken stats (exact, {n_all} rows): "
        f"p50={lengths[n_all // 2]} | p95={lengths[int(n_all * 0.95)]} | max={lengths[-1]}"
    )
    print(
        f"Kept <= {MAX_SEQ_LENGTH}: {len(tokenized_records)} | "
        f"Dropped > {MAX_SEQ_LENGTH}: {dropped_over_limit} | "
        f"Dropped malformed: {dropped_bad_format}"
    )

    FIT_JSONL.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_raw_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Saved filtered training JSONL -> {FIT_JSONL}")

    # Visual sanity check for masking (verify tool outputs are masked and EOS is kept).
    for label, sample in [("single_turn", sample_single), ("multi_turn", sample_multi)]:
        if sample is None:
            continue
        target_ids = [tid for tid in sample["labels"] if tid != -100]
        print(f"\n--- Preflight check ({label}, roles={sample['roles']}) ---")
        print("Masked prompt tail:", repr(sample["prompt_tail"]))
        print("Trained completion:", repr(tokenizer.decode(target_ids, skip_special_tokens=False)))

    train_ds = Dataset.from_list(tokenized_records)

    # -----------------------------------------------------------------------
    # 3. Attach LoRA adapters (same core recipe as v1)
    # -----------------------------------------------------------------------
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(5, round(total_steps * 0.05))
    print(
        f"\nTraining schedule: ~{steps_per_epoch} steps/epoch | "
        f"{total_steps} total | warmup_steps={warmup_steps}"
    )

    # -----------------------------------------------------------------------
    # 4. Train with TRL SFTTrainer (final-assistant-only loss)
    # -----------------------------------------------------------------------
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    sft_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=WEIGHT_DECAY,
        optim="adamw_8bit",
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        dataloader_num_workers=0,
        seed=SEED,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        data_collator=data_collator,
        args=sft_args,
    )

    train_stats = trainer.train()
    peak_gb = torch.cuda.max_memory_reserved() / (1024**3)
    print(
        f"\nTraining complete! runtime={train_stats.metrics.get('train_runtime', 0):.1f}s | "
        f"train_loss={train_stats.metrics.get('train_loss', float('nan')):.4f} | "
        f"peak_vram={peak_gb:.2f} GB"
    )

    # -----------------------------------------------------------------------
    # 5. Save unmerged 16-bit LoRA adapter + tokenizer BEFORE GGUF export
    # -----------------------------------------------------------------------
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"Saved unmerged LoRA adapter -> {ADAPTER_DIR}")

    # Free trainer/optimizer tensors before merging & quantizing to GGUF.
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 6. Export Q4_K_M GGUF
    # -----------------------------------------------------------------------
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nExporting Q4_K_M GGUF -> {GGUF_DIR} ...")
    model.save_pretrained_gguf(
        str(GGUF_DIR),
        tokenizer,
        quantization_method="q4_k_m",
    )

    # Unsloth may append a "_gguf" suffix to the output directory name.
    gguf_dirs = [GGUF_DIR, GGUF_DIR.parent / f"{GGUF_DIR.name}_gguf"]
    gguf_files = sorted(
        {
            path
            for directory in gguf_dirs
            if directory.exists()
            for path in directory.rglob("*.gguf")
        }
    )
    print("\nGenerated GGUF files:")
    for path in gguf_files:
        size_mb = path.stat().st_size / (1024**2)
        print(f"  {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
