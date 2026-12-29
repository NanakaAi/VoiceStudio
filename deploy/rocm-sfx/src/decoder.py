"""Inference-only audio decoder for the continuous MOSS 48 kHz model."""

import math
import torch
from torch import nn
from moss_soundeffect_v2.diffsynth.models.dac_vae import Decoder


class DAC(nn.Module):
    def __init__(self, config):
        super().__init__()
        if not config["continuous"] or config["sample_rate"] != 48000:
            raise ValueError("Expected the continuous 48 kHz decoder")
        dim = config["latent_dim"]
        self.hop_length = math.prod(config["encoder_rates"])
        self.post_quant_conv = nn.Conv1d(dim, dim, 1)
        self.decoder = Decoder(dim, config["decoder_dim"], config["decoder_rates"])

    @classmethod
    def load(cls, path):
        # Loading only the decoder avoids allocating the unused audio encoder.
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            model = cls(data["metadata"]["kwargs"])
        weights = {
            k: v
            for k, v in data["state_dict"].items()
            if k.startswith(("decoder.", "post_quant_conv."))
        }
        model.load_state_dict(weights, assign=True, strict=True)
        for layer in model.decoder.modules():
            if hasattr(layer, "weight_g"):
                nn.utils.remove_weight_norm(layer)
        return model.eval().requires_grad_(False)

    def decode(self, latents):
        return self.decoder(self.post_quant_conv(latents))
