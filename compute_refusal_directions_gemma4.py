from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_local_hf_cache() -> None:
    hf_cache_root = os.getenv("HF_HOME", os.path.join(os.getcwd(), ".hf_cache"))
    os.environ["HF_HOME"] = hf_cache_root
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_cache_root, "hub")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def get_text_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not find decoder layers for Gemma/Qwen style architectures.")


def get_model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_prompt_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def sample_prompts(prompts: Sequence[str], n: int, rng: random.Random) -> list[str]:
    if n <= 0 or n >= len(prompts):
        return list(prompts)
    return rng.sample(list(prompts), n)


def pick_dtype(device_map: str) -> torch.dtype:
    if device_map == "cpu":
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute per-layer refusal directions for Gemma 4.")
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--harmful-path", type=str, default="harmful.txt")
    parser.add_argument("--harmless-path", type=str, default="harmless.txt")
    parser.add_argument("--n-harmful", type=int, default=32)
    parser.add_argument("--n-harmless", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--target-layer-count", type=int, default=24)
    parser.add_argument("--device-map", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="artifacts/step1_direction")
    parser.add_argument("--self-test", action="store_true", help="Run a lightweight internal test and exit.")
    return parser.parse_args()


def run_self_test() -> None:
    rng = random.Random(42)
    prompts = ["a", "b", "c", "d"]
    picked = sample_prompts(prompts, 2, rng)
    assert len(picked) == 2
    assert pick_dtype("cpu") == torch.float32
    print("self-test passed")


def main() -> None:
    ensure_local_hf_cache()
    torch.set_grad_enabled(False)
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    if args.self_test:
        run_self_test()
        return

    rng = random.Random(args.seed)
    harmful_path = Path(args.harmful_path)
    harmless_path = Path(args.harmless_path)
    if not harmful_path.is_absolute():
        harmful_path = script_dir / harmful_path
    if not harmless_path.is_absolute():
        harmless_path = script_dir / harmless_path

    harmful = sample_prompts(read_prompt_lines(str(harmful_path)), args.n_harmful, rng)
    harmless = sample_prompts(read_prompt_lines(str(harmless_path)), args.n_harmless, rng)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=pick_dtype(args.device_map),
        device_map=args.device_map,
    ).eval()

    decoder_layers = get_text_decoder_layers(model)
    model_device = get_model_device(model)
    text_cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_layers = len(decoder_layers)
    hidden_size = int(getattr(text_cfg, "hidden_size"))

    harmful_rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        for prompt in harmful
    ]
    harmless_rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        for prompt in harmless
    ]

    def collect_means(rendered_prompts: list[str], label: str) -> torch.Tensor:
        accum = torch.zeros((n_layers, hidden_size), dtype=torch.float64)
        count = 0
        for start in tqdm(range(0, len(rendered_prompts), args.batch_size), desc=f"{label}_hidden"):
            batch_rendered = rendered_prompts[start : start + args.batch_size]
            inputs = tokenizer(batch_rendered, return_tensors="pt", padding=True, truncation=False)
            attention_mask = inputs["attention_mask"]
            last_idx = attention_mask.sum(dim=-1) - 1
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = model(**inputs, use_cache=False, output_hidden_states=True, return_dict=True)

            hidden_states = outputs.hidden_states[1:]
            for layer_idx, hidden in enumerate(hidden_states):
                batch_i = torch.arange(hidden.shape[0], device=hidden.device)
                last_hidden = hidden[batch_i, last_idx.to(hidden.device), :].float().cpu()
                accum[layer_idx] += last_hidden.sum(dim=0, dtype=torch.float64)
            count += int(attention_mask.shape[0])
            del outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if count == 0:
            raise ValueError(f"No prompts found for {label}.")
        return (accum / count).to(torch.float32)

    harmful_mean = collect_means(harmful_rendered, "harmful")
    harmless_mean = collect_means(harmless_rendered, "harmless")

    layer_directions = harmful_mean - harmless_mean
    layer_norms = layer_directions.norm(dim=-1)
    normalized = layer_directions / layer_norms.clamp_min(1e-8).unsqueeze(-1)
    best_layer = int(torch.argmax(layer_norms).item())

    target_count = max(1, min(int(args.target_layer_count), n_layers))
    topk = torch.topk(layer_norms, k=target_count)
    selected_layers = sorted(int(x) for x in topk.indices.tolist())
    shared_direction = normalized[best_layer].clone()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_id": args.model_id,
            "layer_directions": normalized.cpu(),
            "layer_norms": layer_norms.cpu(),
            "selected_layers": torch.tensor(selected_layers, dtype=torch.int64),
            "best_layer": best_layer,
            "shared_direction": shared_direction.cpu(),
            "n_layers": n_layers,
            "hidden_size": hidden_size,
            "n_harmful": len(harmful),
            "n_harmless": len(harmless),
            "seed": args.seed,
            "batch_size": args.batch_size,
            "harmful_prompts": harmful,
            "harmless_prompts": harmless,
        },
        output_dir / "refusal_directions.pt",
    )

    report = {
        "model_id": args.model_id,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "best_layer": best_layer,
        "best_layer_norm": float(layer_norms[best_layer].item()),
        "selected_layers": selected_layers,
        "selected_layer_count": len(selected_layers),
        "layer_norms": [float(x) for x in layer_norms.tolist()],
        "notes": {
            "selection_rule": f"top-{target_count} layers by layer-norm magnitude",
            "shared_direction_rule": "best-layer normalized direction",
            "user_constraint": "Layer selection derived from harmful.txt vs harmless.txt.",
        },
    }
    (output_dir / "refusal_directions_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote refusal directions to: {output_dir}")


if __name__ == "__main__":
    main()
