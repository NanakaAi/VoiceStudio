#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
assets=${1:?Pass the local OpenMOSS source directory}
image=${2:?Pass the new image tag}
revision=${3:?Pass the Git commit used for the web build}
base=${4:?Pass a locally available, matching VoiceStudio ROCm image}
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
docker image inspect "$base" >/dev/null
test -f frontend/dist/index.html
# Only stage application files. Never copy models, credentials or the data volume.
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
mkdir -p "$context"/{vendor,backend/engines,backend/services,backend/api/routers,frontend}
cp pyproject.toml deploy/rocm-sfx/{Dockerfile,manifest.json} "$assets/LICENSE" "$context/"
cp -R deploy/rocm-sfx/src "$assets/moss_soundeffect_v2" "$context/"
cp "$assets/vendor/ftfy-6.3.1-py3-none-any.whl" "$context/vendor/"
mkdir "$context/backend/engines/moss_sfx"
cp backend/engines/moss_sfx/*.py "$context/backend/engines/moss_sfx/"
cp backend/api/routers/sfx.py "$context/backend/api/routers/"
cp backend/services/sidecar_install.py "$context/backend/services/"
cp -R frontend/dist "$context/frontend/"
chmod -R a+rX "$context/backend" "$context/frontend"
docker build --network=none --pull=false --build-arg "BASE_IMAGE=$base" \
    --build-arg "BUILD_COMMIT=$revision" -t "$image" "$context"
