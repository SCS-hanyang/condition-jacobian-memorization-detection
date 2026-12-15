"""Deterministic noise, embedding, and VJP utilities for the detector."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Any, Sequence
import torch


def measure_features(unet, embeddings, noise, prompts, noise_index, *, timestep,
                     prediction_type, alpha_prod_t, num_probes=4,
                     distribution="rademacher", probe_seed=123456,
                     variant="both", norm_mode="default"):
    """Estimate squared Frobenius norms by shared output-space VJPs.

    `jc` differentiates only the text embeddings. `joint` and `both` request
    both gradients in the same backward pass. The input feature uses the
    identity-corrected score Jacobian Jx + I from Eq. 9.
    """
    joint = variant != "jc"
    x = noise.detach().requires_grad_(joint)
    c = embeddings.detach().requires_grad_(True)
    b, _, height, width = x.shape
    t = torch.tensor(timestep, device=x.device, dtype=torch.long)
    output = unet(x, t, encoder_hidden_states=c).sample
    output = convert_model_output_to_score(torch, output, x, prediction_type,
                                          alpha_prod_t)
    inputs = (x, c) if joint else (c,)
    accumulators = [torch.zeros(b, dtype=torch.float32, device=x.device) for _ in inputs]
    for k in range(num_probes):
        probe = make_hutchinson_batch(torch, output.shape, output.dtype, output.device,
            distribution, probe_seed, height, width, prompts, [noise_index] * b, k)
        gradients = torch.autograd.grad(output, inputs, grad_outputs=probe,
            retain_graph=k < num_probes - 1, create_graph=False)
        for i, gradient in enumerate(gradients):
            if joint and i == 0:
                gradient = gradient + probe
            flat = gradient.reshape(b, -1)
            # Accumulate per-probe squared norms in float32.
            square = flat.float().square().sum(1) if norm_mode == "float32" else flat.norm(dim=1).square()
            accumulators[i] += square.detach()
    names = ["jx", "jc"] if joint else ["jc"]
    result = {}
    for name, accumulator in zip(names, accumulators, strict=True):
        square = (accumulator / num_probes).detach().cpu()
        if not torch.isfinite(square).all():
            raise RuntimeError("Non-finite norms. Try --dtype float32 --norm-mode float32.")
        result[name + "_frobenius_sq"] = square
        result[name + "_score"] = square.sqrt()
    return result


@dataclass(frozen=True)
class PromptRecord:
    category: str
    prompt_file: str
    prompt_index: int
    source_line: int
    prompt: str

def generate_initial_noise(
    torch: Any,
    channels: int,
    height: int,
    width: int,
    noise_seed: int,
) -> Any:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(noise_seed)
    return torch.randn(
        (channels, height, width),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    )

def convert_model_output_to_score(
    torch: Any,
    model_output: Any,
    latents: Any,
    prediction_type: str,
    alpha_prod_t: float,
) -> Any:
    """Convert the scheduler-native prediction to the normalized score."""
    alpha = torch.as_tensor(
        alpha_prod_t,
        device=latents.device,
        dtype=latents.dtype,
    )
    sigma = (1.0 - alpha).sqrt()
    sqrt_alpha = alpha.sqrt()

    if prediction_type == "epsilon":
        pred_noise = model_output
    elif prediction_type == "v_prediction":
        pred_noise = sqrt_alpha * model_output + sigma * latents
    elif prediction_type == "sample":
        pred_noise = (latents - sqrt_alpha * model_output) / sigma
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type!r}.")

    return -pred_noise / sigma

def encode_prompt_batch(
    torch: Any,
    tokenizer: Any,
    text_encoder: Any,
    prompts: Sequence[str],
    device: Any,
) -> Any:
    if not prompts:
        raise ValueError("prompts must contain at least one prompt.")
    tokenized = tokenizer(
        list(prompts),
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokenized.input_ids.to(device)
    attention_mask = None
    if getattr(text_encoder.config, "use_attention_mask", False):
        attention_mask = tokenized.attention_mask.to(device)
    with torch.no_grad():
        embedding = text_encoder(
            input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
    return embedding.detach()

def deterministic_probe_seed(
    base_seed: int,
    height: int,
    width: int,
    category: str,
    prompt_index: int,
    noise_index: int,
    probe_index: int,
) -> int:
    key = (
        f"{base_seed}|{height}x{width}|{category}|{prompt_index}|"
        f"{noise_index}|{probe_index}"
    ).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") & (2**63 - 1)

def make_hutchinson_batch(
    torch: Any,
    output_shape: Sequence[int],
    output_dtype: Any,
    output_device: Any,
    distribution: str,
    base_seed: int,
    height: int,
    width: int,
    prompts: Sequence[PromptRecord],
    noise_indices: Sequence[int],
    probe_index: int,
) -> Any:
    batch_size = int(output_shape[0])
    if batch_size != len(prompts) or batch_size != len(noise_indices):
        raise ValueError(
            "Probe output, prompts, and noise indices must have the same "
            f"batch size: {batch_size}, {len(prompts)}, "
            f"{len(noise_indices)}."
        )
    sample_shape = tuple(output_shape[1:])
    samples = []
    for prompt, noise_index in zip(prompts, noise_indices, strict=True):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            deterministic_probe_seed(
                base_seed=base_seed,
                height=height,
                width=width,
                category=prompt.category,
                prompt_index=prompt.prompt_index,
                noise_index=noise_index,
                probe_index=probe_index,
            )
        )
        if distribution == "gaussian":
            sample = torch.randn(
                sample_shape,
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
        elif distribution == "rademacher":
            sample = torch.randint(
                0,
                2,
                sample_shape,
                generator=generator,
                device="cpu",
                dtype=torch.int8,
            ).mul_(2).sub_(1)
        else:
            raise ValueError(
                f"Unsupported Hutchinson probe distribution: {distribution!r}."
            )
        samples.append(sample)
    probes = torch.stack(samples, dim=0)
    return probes.to(device=output_device, dtype=output_dtype)
