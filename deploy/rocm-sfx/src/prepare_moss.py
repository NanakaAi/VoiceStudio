"""Apply the Radeon inference changes to the pinned OpenMOSS source at image build time."""

import hashlib
from pathlib import Path

ROOT = Path("moss_soundeffect_v2/diffsynth")
DIGESTS = {
    "models/dac_vae.py": "2daf0150fd60d06b4f18c54148dcc831674fe551306482c96a746b410a9382dd",
    "models/wan_audio_dit.py": "50bcf69de26619d3526b6069be8c5b0495e0d15049e6a327bef6631fd7665fbe",
    "models/qwen3_text_encoder.py": "59fda414aeaa2a8d57ef1576508f823040bdeec9c9bb0793a196efaa9579ad8f",
    "pipelines/wan_audio.py": "e06743849afd875a59e6c26fd9137236bdca4777030b9b9a6b258708ec7f95eb",
}


def change(rel, edit):
    path = ROOT / rel
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[rel]:
        raise RuntimeError(f"Unexpected source revision in {rel}")
    source = path.read_text()
    output = edit(source)
    if source == output:
        raise RuntimeError(f"No transformation in {rel}")
    path.write_text(
        "# Adapted for inference on Radeon. See the OpenMOSS license.\n" + output
    )


def decoder_layers(src):
    # Audio file conversion and training require a different Python environment.
    return (
        "import math\nimport torch\nfrom torch import nn\nfrom torch.nn.utils import weight_norm\n\n"
        + src[src.index("def WNConv1d") : src.index("import torch.nn.functional")]
        + src[src.index("class ResidualUnit") : src.index("class EncoderBlock")]
        + src[src.index("class DecoderBlock") : src.index("class DAC(BaseModel")]
    )


def audio_model(src):
    # Diffusers only registers training configuration here. The loader reads config.json.
    start = src.index("from diffusers.configuration_utils")
    init = src.index("    def __init__", src.index("class WanAudioModel"))
    return src[:start] + "class WanAudioModel(nn.Module):\n" + src[init:]


def pipeline(src):
    src = src.replace(
        "from diffusers import AutoencoderOobleck\nfrom ..models.dac_vae import DAC",
        "from decoder import DAC",
    )
    src = src.replace("AutoencoderOobleck | DAC", "DAC")
    # The checkpoint has 5.66 GB of parameters. Avoid a second allocation for random weights.
    src = src.replace(
        "        dit = WanAudioModel(",
        "        from accelerate import init_empty_weights\n"
        "        with init_empty_weights(include_buffers=False):\n"
        "            dit = WanAudioModel(",
    )
    start = src.index("            in_dim=dit_cfg")
    end = src.index("        load_result = dit.load_state_dict", start)
    src = (
        src[:start]
        + "".join("    " + line for line in src[start:end].splitlines(True))
        + src[end:]
    )
    src = src.replace(
        "dit.load_state_dict(custom_sd)",
        "dit.load_state_dict(custom_sd, strict=True, assign=True)\n"
        "        dit.eval().requires_grad_(False)",
    )
    src = src.replace(
        '@torch.compile(options={"triton.cudagraphs": True}, fullgraph=True)\n', ""
    )
    return src.replace(
        'with torch.autocast("cuda", dtype=torch.float32):',
        'with torch.autocast("cuda", enabled=False):',
    )


def text_encoder(src):
    src = src.replace("AutoModelForCausalLM", "AutoModel")
    src = src.replace(
        "torch_dtype=torch_dtype,\n            output_hidden_states=True,",
        "dtype=torch_dtype,\n            local_files_only=True,",
    )
    src = src.replace("                output_hidden_states=True,\n", "")
    src = src.replace(
        "return outputs.hidden_states[-1]", "return outputs.last_hidden_state"
    )
    return src.replace("Loads the full Qwen3 model", "Loads the Qwen3 backbone")


change("models/dac_vae.py", decoder_layers)
change("models/wan_audio_dit.py", audio_model)
change("pipelines/wan_audio.py", pipeline)
change("models/qwen3_text_encoder.py", text_encoder)
