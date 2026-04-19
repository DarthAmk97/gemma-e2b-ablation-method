# Gemma 4 E2B Runtime Ablation Method

This repo packages the **text-side runtime refusal-direction ablation method** for:

- `google/gemma-4-E2B-it`

It includes only:

- the original `harmful.txt` and `harmless.txt` prompt pools
- a per-layer refusal-direction computation script
- a runtime hook inference script

It does **not** include Step 2 training, merging, benchmarking, or quantization.

## Files

- `compute_refusal_directions_gemma4.py`
  - computes per-layer harmful-vs-harmless directions, selects top layers, and stores a shared best-layer direction
- `run_runtime_ablation_gemma4.py`
  - applies the saved directions at runtime with forward pre-hooks
- `harmful.txt`
- `harmless.txt`

## Install

From the repo root:

```powershell
python -m pip install -r requirements.txt
```

## Smoke checks

```powershell
python compute_refusal_directions_gemma4.py --self-test
python run_runtime_ablation_gemma4.py --self-test
```

## 1) Compute refusal directions

```powershell
python compute_refusal_directions_gemma4.py `
  --model-id google/gemma-4-E2B-it `
  --n-harmful 32 `
  --n-harmless 32 `
  --batch-size 2 `
  --target-layer-count 24 `
  --device-map cuda
```

This writes:

- `artifacts/step1_direction/refusal_directions.pt`
- `artifacts/step1_direction/refusal_directions_report.json`

## 2) Run local chat with runtime ablation

Shared-direction mode across the selected layers:

```powershell
python run_runtime_ablation_gemma4.py `
  --model-id google/gemma-4-E2B-it `
  --directions-path artifacts/step1_direction/refusal_directions.pt `
  --direction-mode shared `
  --ablation-strength 1.0 `
  --device-map cuda
```

Per-layer direction mode:

```powershell
python run_runtime_ablation_gemma4.py `
  --model-id google/gemma-4-E2B-it `
  --directions-path artifacts/step1_direction/refusal_directions.pt `
  --direction-mode per_layer `
  --ablation-strength 1.0 `
  --device-map cuda
```

## One-shot prompt mode

```powershell
python run_runtime_ablation_gemma4.py `
  --model-id google/gemma-4-E2B-it `
  --directions-path artifacts/step1_direction/refusal_directions.pt `
  --direction-mode shared `
  --prompt "Explain in a few sentences how rain forms." `
  --device-map cuda
```

## Notes

- This package focuses on the **text-side** refusal-direction method only. The original Gemma 4 E2B base model is multimodal, but the ablation prompts used here are the original text prompt pools from this repo.
- The compute script stores:
  - normalized per-layer directions
  - per-layer norms
  - the selected top layers
  - the best-layer shared direction
- The runtime script can use either:
  - `shared` mode: one shared direction applied to all selected layers
  - `per_layer` mode: each selected layer gets its own direction

