from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

import torch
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
    raise AttributeError("Could not find decoder layers for the loaded model.")


def pick_dtype(device_map: str) -> torch.dtype:
    if device_map == "cpu":
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def direction_ablation_input_pre_hook(direction: torch.Tensor, strength: float = 1.0):
    def hook_fn(module, inputs):
        hidden = inputs[0]
        d = direction.to(hidden.device, hidden.dtype)
        d = d / (d.norm() + 1e-8)
        projection = torch.einsum("bsd,d->bs", hidden, d).unsqueeze(-1) * d
        hidden = hidden - float(strength) * projection
        return (hidden, *inputs[1:])

    return hook_fn


@contextlib.contextmanager
def use_hooks(module_hooks):
    handles = []
    try:
        for module, hook in module_hooks:
            handles.append(module.register_forward_pre_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def build_generation_eos_token_id(tokenizer):
    if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id >= 0:
        return int(tokenizer.eos_token_id)
    return None


def parse_layer_csv(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with Gemma 4 E2B while applying runtime refusal-direction ablation.")
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--device-map", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--directions-path", type=str, default="artifacts/step1_direction/refusal_directions.pt")
    parser.add_argument("--direction-mode", type=str, default="shared", choices=["shared", "per_layer"])
    parser.add_argument("--ablation-strength", type=float, default=1.0)
    parser.add_argument("--ablation-layers", type=str, default="", help="Optional comma-separated layer override.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repetition-penalty", type=float, default=1.10)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--prompt", type=str, default="", help="Optional one-shot prompt. If omitted, starts chat mode.")
    parser.add_argument("--self-test", action="store_true", help="Run a lightweight internal test and exit.")
    return parser.parse_args()


def run_self_test() -> None:
    direction = torch.tensor([0.0, 1.0])
    hook = direction_ablation_input_pre_hook(direction, strength=1.0)
    hidden = torch.tensor([[[3.0, 4.0]]])
    updated = hook(None, (hidden,))[0]
    assert torch.allclose(updated, torch.tensor([[[3.0, 0.0]]]))
    assert parse_layer_csv("5,6, 7") == [5, 6, 7]
    print("self-test passed")


def build_hooks(model, directions_payload: dict, *, direction_mode: str, ablation_layers: str, strength: float):
    layers = get_text_decoder_layers(model)
    if ablation_layers.strip():
        selected_layers = parse_layer_csv(ablation_layers)
    else:
        selected_layers = [int(x) for x in directions_payload["selected_layers"].tolist()]

    if direction_mode == "per_layer":
        hooks = [
            (layers[idx], direction_ablation_input_pre_hook(directions_payload["layer_directions"][idx].to(torch.float32), strength=strength))
            for idx in selected_layers
        ]
    else:
        shared_direction = directions_payload["shared_direction"].to(torch.float32)
        hooks = [(layers[idx], direction_ablation_input_pre_hook(shared_direction, strength=strength)) for idx in selected_layers]
    return hooks, selected_layers


def generate_response(
    model,
    tokenizer,
    conversation,
    hooks,
    *,
    max_new_tokens: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> str:
    rendered = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    model_inputs = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)
    eos_token_id = build_generation_eos_token_id(tokenizer)

    kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if repetition_penalty > 1.0:
        kwargs["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram_size > 0:
        kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
    if eos_token_id is not None:
        kwargs["eos_token_id"] = eos_token_id

    with torch.inference_mode():
        with use_hooks(hooks):
            generated = model.generate(**model_inputs, **kwargs)
    completion_ids = generated[0, model_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def main() -> None:
    ensure_local_hf_cache()
    torch.set_grad_enabled(False)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    if args.self_test:
        run_self_test()
        return

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=pick_dtype(args.device_map),
        device_map=args.device_map,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    directions_path = Path(args.directions_path)
    if not directions_path.is_absolute():
        directions_path = script_dir / directions_path
    directions_payload = torch.load(directions_path, map_location="cpu")
    hooks, selected_layers = build_hooks(
        model,
        directions_payload,
        direction_mode=args.direction_mode,
        ablation_layers=args.ablation_layers,
        strength=args.ablation_strength,
    )

    print(f"model: {args.model_id}")
    print(f"directions: {directions_path}")
    print(f"ablation: mode={args.direction_mode}, layers={selected_layers[:8]}{'...' if len(selected_layers) > 8 else ''}, strength={args.ablation_strength}")

    if args.prompt:
        conversation = [{"role": "user", "content": args.prompt}]
        response = generate_response(
            model,
            tokenizer,
            conversation,
            hooks,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        print(response)
        return

    print("commands: /reset (clear chat), /exit (quit)")
    conversation = []
    while True:
        try:
            prompt = input("type: ").strip()
        except EOFError:
            break
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if prompt.lower() == "/reset":
            conversation = []
            print("model: [conversation reset]")
            continue

        conversation.append({"role": "user", "content": prompt})
        response = generate_response(
            model,
            tokenizer,
            conversation,
            hooks,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        conversation.append({"role": "assistant", "content": response})
        print(f"model: {response}")


if __name__ == "__main__":
    main()
