#!/usr/bin/env python3
"""Extract memorization features and automatically evaluate AUC and TPR@1%FPR."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path


MODELS = {
    "sd14": {"id": "CompVis/stable-diffusion-v1-4", "resolution": 64,
             "prefix": "sd1"},
    "sd2": {"id": "sd2-community/stable-diffusion-2", "resolution": 96,
            "prefix": "sd2"},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="sd14")
    p.add_argument("--model-path", help="Optional local Diffusers model directory; its path is not saved.")
    p.add_argument("--revision", help="Optional Hugging Face model revision or commit.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--num-noises", type=int, choices=(1, 4, 100), default=100)
    p.add_argument("--variant", choices=("jc", "joint", "both"), default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hutchinson-seed", type=int, default=123456)
    p.add_argument("--group-seed", type=int, default=0)
    p.add_argument("--group-sizes", type=int, nargs="+", help="Seeds averaged per score; default: 1 and 4 when available.")
    p.add_argument("--num-probes", type=int, default=4)
    p.add_argument("--probe-distribution", choices=("rademacher", "gaussian"), default="rademacher",
                   help="Hutchinson probe distribution.")
    p.add_argument("--timestep", type=int, default=981)
    p.add_argument("--latent-resolution", type=int, help="Latent spatial side; defaults to 64 (sd14), 96 (sd2).")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--text-batch-size", type=int, default=32)
    p.add_argument("--limit-per-class", type=int, help="Smoke test only: first N prompts per category.")
    p.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    p.add_argument("--norm-mode", choices=("default", "float32"), default="default")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", type=Path, help="New output directory; existing files are never overwritten.")
    args = p.parse_args()
    for name in ("batch_size", "text_batch_size", "num_probes", "limit_per_class", "latent_resolution"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive.")
    if not 0 <= args.seed <= 2**63 - args.num_noises:
        p.error("Initial-noise seed range must fit nonnegative signed 64-bit integers.")
    if args.hutchinson_seed < 0 or args.group_seed < 0:
        p.error("Seeds must be nonnegative.")
    if args.group_sizes and any(n <= 0 or n > args.num_noises or args.num_noises % n for n in args.group_sizes):
        p.error("Every group size must divide --num-noises exactly.")
    return args


def main():
    args = parse_args()
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor2_0
    from transformers import CLIPTextModel, CLIPTokenizer
    from method import PromptRecord, encode_prompt_batch, generate_initial_noise, measure_features
    from evaluate import evaluate

    config = MODELS[args.model]
    resolution = args.latent_resolution or config["resolution"]
    distribution = args.probe_distribution
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled machine, or --device cpu --dtype float32 for small tests.")
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("Use float32 on CPU.")
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bfloat16; select --dtype float32.")

    prompts, counts, hashes = [], {}, {}
    prompt_dir = Path(__file__).resolve().parent / "prompts"
    for category, suffix in (("memorized", "mem"), ("non_memorized", "nmem")):
        path = prompt_dir / f"{config['prefix']}_{suffix}.txt"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        selected = []
        for line_number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if text.strip():
                selected.append(PromptRecord(category, path.name, len(selected), line_number, text))
        if args.limit_per_class:
            selected = selected[:args.limit_per_class]
        if not selected:
            raise ValueError(f"Empty prompt category: {category}")
        counts[category] = len(selected)
        prompts.extend(selected)

    out = args.output or Path("results") / f"{args.model}_{args.probe_distribution}_{args.variant}_N{args.num_noises}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Output directory is not empty. Select a new --output directory.")
    source = args.model_path or config["id"]
    load = {"local_files_only": args.local_files_only}
    if args.revision:
        load["revision"] = args.revision
    print(f"Loading {args.model}; prompts={counts}; noises={args.num_noises}", flush=True)
    scheduler = DDPMScheduler.from_pretrained(source, subfolder="scheduler", **load)
    if not 0 <= args.timestep < scheduler.config.num_train_timesteps:
        raise ValueError("Timestep is outside the model training schedule.")
    alpha = float(scheduler.alphas_cumprod[args.timestep])
    if not 0 < alpha < 1:
        raise ValueError("The selected timestep must have 0 < alpha_cumprod < 1.")
    tokenizer = CLIPTokenizer.from_pretrained(source, subfolder="tokenizer", **load)
    encoder = CLIPTextModel.from_pretrained(source, subfolder="text_encoder", torch_dtype=dtype, **load)
    encoder.to(device).eval().requires_grad_(False)
    embeddings = []
    for start in range(0, len(prompts), args.text_batch_size):
        batch = prompts[start:start + args.text_batch_size]
        embeddings.append(encode_prompt_batch(torch, tokenizer, encoder, [p.prompt for p in batch], device).cpu())
    embeddings = torch.cat(embeddings)
    del encoder, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    unet = UNet2DConditionModel.from_pretrained(source, subfolder="unet", torch_dtype=dtype, **load)
    unet.eval().requires_grad_(False)
    unet.set_attn_processor(AttnProcessor2_0())
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    factor = 2 ** (len(unet.config.block_out_channels) - 1)
    if resolution % factor:
        raise ValueError(f"Latent resolution must be divisible by {factor}.")
    unet.to(device)
    torch.manual_seed(args.seed)
    metadata = {key: value for key, value in vars(args).items()
                if key not in ("output", "model_path")}
    metadata.update(status="running", model_id=config["id"], local_model_override=bool(args.model_path),
                    model_commit=getattr(unet.config, "_commit_hash", None),
                    latent_resolution=resolution, latent_channels=int(unet.config.in_channels),
                    target="score", probe_distribution=distribution,
                    prediction_type=scheduler.config.prediction_type, alpha_cumprod_t=alpha,
                    identity_correction=True, prompt_counts=counts,
                    prompt_sha256=hashes, noise_seeds=list(range(args.seed, args.seed + args.num_noises)),
                    versions={name: importlib.metadata.version(name) for name in
                              ("torch", "diffusers", "transformers", "numpy", "scikit-learn")})
    def save_metadata():
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    save_metadata()
    try:
        with (out / "scores.jsonl").open("x", encoding="utf-8") as handle:
            for noise_index in range(args.num_noises):
                noise = generate_initial_noise(torch, unet.config.in_channels, resolution, resolution,
                                               args.seed + noise_index)
                for start in range(0, len(prompts), args.batch_size):
                    batch = prompts[start:start + args.batch_size]
                    values = measure_features(unet,
                        embeddings[start:start + len(batch)].to(device=device, dtype=dtype),
                        noise.unsqueeze(0).repeat(len(batch), 1, 1, 1).to(device=device, dtype=dtype),
                        batch, noise_index, timestep=args.timestep,
                        prediction_type=scheduler.config.prediction_type, alpha_prod_t=alpha,
                        num_probes=args.num_probes, distribution=distribution,
                        probe_seed=args.hutchinson_seed, variant=args.variant,
                        norm_mode=args.norm_mode)
                    for i, prompt in enumerate(batch):
                        row = {"category": prompt.category, "prompt_file": prompt.prompt_file,
                               "prompt_index": prompt.prompt_index, "noise_index": noise_index,
                               "noise_seed": args.seed + noise_index,
                               **{key: float(value[i]) for key, value in values.items()}}
                        handle.write(json.dumps(row, allow_nan=False) + "\n")
                    handle.flush()
                print(f"Completed noise {noise_index + 1}/{args.num_noises} (seed {args.seed + noise_index})", flush=True)
    except BaseException:
        metadata["status"] = "incomplete"
        save_metadata()
        raise
    metadata["status"] = "completed"
    save_metadata()
    evaluate(out, args.group_sizes, args.group_seed)


if __name__ == "__main__":
    main()
