"""One text prompt, fixed 30-second model context, 48 kHz mono."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from moss_soundeffect_v2.diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
from rocm_audio import RadeonDecoder


def prepare_transformer(model):
    # Only pre-cast weights used under autocast. The time and norm paths need float32.
    for part in (model.blocks, model.text_embedding, model.head):
        for layer in part.modules():
            if isinstance(layer, nn.Linear):
                layer.to(dtype=torch.bfloat16)
    return model


def prepare_context(model, embeddings):
    # Each step attends to the same prompt. Keep the keys and values local to this request.
    text = model.text_embedding(embeddings)
    result = []
    for block in model.blocks:
        attn = block.cross_attn
        result.append((attn.norm_k(attn.k(text)), attn.v(text)))
    return result


def predict(model, latents, timestep, context, freqs):
    with torch.autocast("cuda", enabled=False):
        t = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep))
        modulation = model.time_projection(t).unflatten(1, (6, model.dim))
    # A one-tap convolution is a linear projection. Avoid a full convolution search on ROCm.
    proj = model.patch_embedding
    x = F.linear(latents.transpose(1, 2), proj.weight.squeeze(-1), proj.bias)
    x = x.expand(context[0][0].shape[0], -1, -1)
    for block, (k, v) in zip(model.blocks, context, strict=True):
        shift, scale, gate, shift_f, scale_f, gate_f = (
            block.modulation + modulation
        ).chunk(6, dim=1)
        x = x + gate * block.self_attn(block.norm1(x) * (1 + scale) + shift, freqs)
        attn = block.cross_attn
        q = attn.norm_q(attn.q(block.norm3(x)))
        x = x + attn.o(attn.attn(q, k, v))
        x = x + gate_f * block.ffn(block.norm2(x) * (1 + scale_f) + shift_f)
    return model.unpatchify(model.head(x, t), (x.shape[1],))


class Renderer:
    def __init__(self, pipeline):
        self.pipe = pipeline
        self.sample_rate = pipeline.sample_rate
        self.pipe.engine.vae = RadeonDecoder(pipeline.vae)
        prepare_transformer(pipeline.transformer)

    @torch.no_grad()
    def __call__(
        self, prompt, seconds, num_inference_steps, cfg_scale, seed, negative_prompt=""
    ):
        pipe = self.pipe
        if not 0 < seconds <= pipe.max_inference_seconds or num_inference_steps < 1:
            raise ValueError("Invalid duration or step count")
        frames = pipe.max_inference_seconds * self.sample_rate // pipe.vae.hop_length
        n = round(seconds * self.sample_rate)
        dit = pipe.transformer
        scheduler = pipe.scheduler
        scheduler.set_timesteps(num_inference_steps, shift=5.0)
        times = scheduler.timesteps.to("cuda")
        increments = torch.diff(scheduler.sigmas, append=torch.zeros(1)).to("cuda")
        latents = pipe.engine.generate_noise(
            (1, pipe.engine.audio_latent_dim, frames), seed=seed
        )
        freqs = torch.cat([f[:frames] for f in dit.freqs], dim=-1).reshape(
            frames, 1, -1
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text = f"{prompt.strip()} duration: {seconds:.1f}s"
            emb = pipe.prompter.encode_prompt([text, negative_prompt])
            context = prepare_context(dit, emb)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                for t, dt in zip(times, increments, strict=True):
                    both = predict(dit, latents, t.view(1), context, freqs)
                    positive, negative = both.float().chunk(2)
                    latents = (
                        latents + (negative + cfg_scale * (positive - negative)) * dt
                    )
        # All decoder layers are local. The extra 16 frames protect the final sample.
        stop = math.ceil(n / pipe.vae.hop_length) + 16
        audio = pipe.vae.decode(latents[..., :stop])[..., :n]
        if not audio.isfinite().all().item():
            raise RuntimeError("Radeon sound effects returned non-finite audio.")
        return audio
