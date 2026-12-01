"""Run the reviewed Qwen QLoRA experiment on an explicitly selected GPU runtime.

No Drive mount, credentials, uploads, serving-model replacement or deployment.
Outputs include the experimental adapter, full predictions and environment lock.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from raft_training_contract import (
    audit_loss_masks,
    compare_scores,
    load_reviewed_splits,
    render_and_audit,
    score_prediction,
)

MODEL_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MODEL_REVISION = "bdd404162d94997f390efbfa660eb3f21cbbc81d"
MAX_LENGTH = 8192


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate(model, tokenizer, rows: list[dict], output: Path, phase: str) -> list[dict]:
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    results = []
    for index, row in enumerate(rows):
        text = tokenizer.apply_chat_template(row["messages"][:2], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        if inputs["input_ids"].shape[1] + 1800 > MAX_LENGTH:
            raise ValueError(f"Generation budget would exceed context: {row['id']}")
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=1800, do_sample=False, use_cache=True,
                                       eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        raw = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        scored = score_prediction(row, raw)
        scored["seconds"] = round(time.monotonic() - started, 3)
        results.append(scored)
        # Persist every example so a runtime interruption does not erase evidence.
        write_json(output / f"{phase}-predictions.json", results)
        print(f"{phase.upper()} {index+1}/{len(rows)} {row['id']} checks={scored['all_checks']}", flush=True)
    return results


def run(data_dir: Path, output: Path, resume: bool = False) -> None:
    # Reject unreviewed labels before importing a GPU stack or downloading a model.
    manifest, splits = load_reviewed_splits(data_dir, for_training=True)
    # Import Unsloth before transformers/peft/trl so its official patches apply.
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # isort: off
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only
    # isort: on

    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU before running; CPU training is not started.")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Output exists; use a new directory or explicit --resume")
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps({"manifest": manifest, "model": MODEL_ID,
                                             "revision": MODEL_REVISION}, sort_keys=True).encode()).hexdigest()
    info_path = output / "run-info.json"
    if resume and info_path.exists():
        prior = json.loads(info_path.read_text(encoding="utf-8"))
        if prior["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume against changed data or model revision")
    info = {"fingerprint": fingerprint, "manifest": manifest, "model_id": MODEL_ID,
            "revision": MODEL_REVISION, "max_seq_length": MAX_LENGTH, "epochs": 2,
            "gpu": torch.cuda.get_device_name(), "python": sys.version, "seed": 3407,
            "weight_training_performed": False, "production_approved": False}
    write_json(info_path, info)
    (output / "pip-freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    print("LOADING_PINNED_MODEL", MODEL_ID, MODEL_REVISION, flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID, revision=MODEL_REVISION, max_seq_length=MAX_LENGTH,
        dtype=None, load_in_4bit=True, trust_remote_code=False,
    )
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.padding_side = "right"
    if tokenizer.eos_token_id == tokenizer.pad_token_id:
        raise ValueError("Qwen EOS must not be masked as padding")
    rendered = {name: render_and_audit(rows, tokenizer, MAX_LENGTH) for name, rows in splits.items()}
    lengths = [{"split": name, "id": r["id"], "tokens": r["token_count"]}
               for name, rows in rendered.items() for r in rows]
    write_json(output / "token-lengths.json", lengths)
    print("DATA_AUDITED", {k: len(v) for k, v in splits.items()}, "max_tokens", max(r["tokens"] for r in lengths), flush=True)

    baseline_path = output / "baseline-predictions.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if resume and baseline_path.exists() else []
    if [r["id"] for r in baseline] != [r["id"] for r in splits["val"]]:
        baseline = evaluate(model, tokenizer, splits["val"], output, "baseline")
    model = FastLanguageModel.get_peft_model(
        model, r=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407,
    )
    FastLanguageModel.for_training(model)
    train_dataset = Dataset.from_list(rendered["train"])
    eval_dataset = Dataset.from_list(rendered["val"])
    config_params = inspect.signature(SFTConfig.__init__).parameters
    length_key = "max_length" if "max_length" in config_params else "max_seq_length"
    args = SFTConfig(
        **{length_key: MAX_LENGTH}, dataset_text_field="text", dataset_num_proc=1, packing=False,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
        warmup_ratio=.05, num_train_epochs=2, learning_rate=1.5e-4,
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="steps", save_steps=25,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        optim="adamw_8bit", weight_decay=.01, lr_scheduler_type="cosine", seed=3407,
        output_dir=str(output / "checkpoints"), report_to="none",
    )
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    tokenizer_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer = SFTTrainer(model=model, **{tokenizer_key: tokenizer}, train_dataset=train_dataset,
                         eval_dataset=eval_dataset, args=args)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                     response_part="<|im_start|>assistant\n")
    audit_loss_masks(trainer.train_dataset, splits["train"], tokenizer)
    audit_loss_masks(trainer.eval_dataset, splits["val"], tokenizer)
    # Trainer construction/masking can restore inference mode in Unsloth.
    # Arm training/checkpointing again before the explicit backward preflight.
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    if not model.training or not model.is_gradient_checkpointing or model.config.use_cache:
        raise RuntimeError("GPU preflight requires training mode, checkpointing and no KV cache")
    # Test the longest training example with gradients, without applying an update.
    longest = max(range(len(rendered["train"])), key=lambda i: rendered["train"][i]["token_count"])
    example = {k: trainer.train_dataset[longest][k] for k in ("input_ids", "attention_mask", "labels")}
    batch = {k: v.to("cuda") for k, v in trainer.data_collator([example]).items()}
    with trainer.compute_loss_context_manager():
        loss = trainer.compute_loss(model, batch)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite preflight loss")
    loss.backward()
    model.zero_grad(set_to_none=True)
    del batch, loss
    gc.collect()
    torch.cuda.empty_cache()
    print("ALL_LOSS_MASKS_AND_GPU_BACKWARD_PASSED", flush=True)
    has_checkpoint = any((output / "checkpoints").glob("checkpoint-*/trainer_state.json"))
    stats = trainer.train(resume_from_checkpoint=True if resume and has_checkpoint else None)
    info.update(weight_training_performed=True, global_step=trainer.state.global_step,
                best_model_checkpoint=trainer.state.best_model_checkpoint, train_metrics=stats.metrics)
    write_json(info_path, info)
    write_json(output / "trainer-log.json", trainer.state.log_history)
    model.save_pretrained(str(output / "experimental-adapter"), safe_serialization=True)
    tokenizer.save_pretrained(str(output / "experimental-adapter"))
    print("EXPERIMENTAL_ADAPTER_SAVED", flush=True)
    adapted = evaluate(model, tokenizer, splits["val"], output, "adapted")
    comparison = compare_scores(baseline, adapted)
    write_json(output / "comparison.json", comparison)
    print("EXPERIMENT_FINISHED", json.dumps(comparison, ensure_ascii=False), flush=True)
    # Checkpoints may be many GB; the download contains only final adapter and reports.
    import zipfile
    with zipfile.ZipFile(output / "lecturer-experiment-results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.rglob("*")):
            if file.is_file() and "checkpoints" not in file.parts and file.suffix != ".zip":
                archive.write(file, file.relative_to(output))
    print("DOWNLOAD_READY", output / "lecturer-experiment-results.zip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("lecturer_colab/data"))
    parser.add_argument("--output", type=Path, default=Path("lecturer_experiment"))
    parser.add_argument("--resume", action="store_true")
    cli = parser.parse_args()
    run(cli.data_dir, cli.output, cli.resume)
