# Offline Radeon sound effects

The optional Linux image supports the Radeon RX 7900 XTX.
It uses the PyTorch installation in the matching VoiceStudio ROCm image.
ROCm is the software that lets PyTorch run on AMD graphics cards.
The model runs in a separate process and reads checkpoints without downloading files.
The installer cannot repair or remove this external engine.

## Build

Use the `production/0.6.3-rocm` branch for the 0.6.3 image below.
For another release, supply a matching local base image and test it before deployment.
Build the web client from the same commit as the server.

Prepare an assets directory outside the checkout with these files.

- Use `moss_soundeffect_v2/` and `LICENSE` from [OpenMOSS](https://github.com/OpenMOSS/MOSS-TTS/tree/934d6826b084c46a0d033402174d5f8ac4ed2519).
  The build verifies the four files it adapts for the Radeon runtime.
- Put the unmodified `ftfy-6.3.1-py3-none-any.whl` in `vendor/`.
  The build checks its digest.
- Keep all model files outside the build directory.
  Use the 17 files listed in `manifest.json` from the [pinned checkpoint](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/e35df4d82fbe87fcd5d14e5d100e349c0c3c076d).

From the repository root, with the project dependencies installed, run these commands.

```sh
revision=$(git rev-parse HEAD)
base=ghcr.io/debpalash/voicestudio@sha256:d262d9104925a5270e8f68a4cfb678f8b866626321b735ee7edaf0f20e6af189
bun run --cwd electron build:web
deploy/rocm-sfx/build.sh /path/to/assets "nanakaai/voicestudio:$revision" "$revision" "$base"
```

## Reuse data

Keep the existing data volume, graphics devices, network settings and secrets.
Select the local image and set `pull_policy: never`.
Add read-only mounts to the same service.

| Container path | Source |
| --- | --- |
| `/opt/moss/checkpoints` | The pinned model directory |
| `/opt/moss/shared` | A directory containing matching tokenizer files, if shared |
| `/opt/moss/wcwidth` | An existing Python `wcwidth` package directory with `__init__.py` |

When sharing tokenizer files, the links `checkpoints/tokenizer/{merges.txt,tokenizer.json,vocab.json}` point to `../../shared/<filename>`.
Keep the source directories available for the lifetime of the service.
Before moving or removing another engine that supplies these files, change the mounts and verify them again.

Run `python /app/backend/engines/moss_sfx/rocm.py` in a container with these mounts to verify every digest.
Check that `GET /api/sfx/status` returns `available: true` and `install_allowed: false`.
Test a request with and without exclusions using the same seed.
The [sound effects guide](../../docs/engines/moss-soundeffect.md) describes the controls and request fields.
