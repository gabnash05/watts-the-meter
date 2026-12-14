#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "$(uname -s)" in
  Linux) torch_index=https://download.pytorch.org/whl/cpu ;;
  Darwin)
    if [[ "$(uname -m)" != arm64 ]]; then
      echo "Use an Apple silicon Mac with a native arm64 terminal for this PyTorch release." >&2
      exit 1
    fi
    torch_index=https://pypi.org/simple
    ;;
  *) echo "Use Linux or macOS, or run showcase/start.ps1 on Windows." >&2; exit 1 ;;
esac

for file in .local-data/v3/parseq-main/hubconf.py \
            .local-data/v4/full-training/detector/weights/best.pt \
            .local-data/v4/full-training/reader-20epoch/best-overall.pt; do
  if [[ ! -f "$file" ]]; then
    echo "Missing $file. Extract the source and weights archives into the same directory." >&2
    exit 1
  fi
done

runtime=.local-data/training/detector-env
if [[ ! -x "$runtime/bin/python" ]]; then
  uv venv --python 3.12 "$runtime"
fi
python="$runtime/bin/python"
uv pip install --python "$python" --index-url "$torch_index" torch==2.7.1 torchvision==0.22.1
uv pip install --python "$python" torch==2.7.1 torchvision==0.22.1 ultralytics==8.3.200 'timm>=1.0.15,<1.1'
uv pip check --python "$python"

if [[ ! -f showcase/dist/index.html ]]; then
  npm --prefix showcase ci --no-audit --no-fund
  npm --prefix showcase run build
fi
echo "Setup complete. Run bash showcase/start.sh to start the application."
