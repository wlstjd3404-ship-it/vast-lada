#!/usr/bin/env bash
set -Eeuo pipefail

DRIVE_URL="${1:-https://drive.google.com/drive/folders/1QgXEonnGwE1Z-SmxzNuvvdJg8YoqR5TV?usp=drive_link}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LADA_DIR="/workspace/lada"

cd "$SCRIPT_DIR"

echo "============================================================"
echo "1단계: 시스템 패키지 확인"
echo "============================================================"

if ! command -v ffmpeg >/dev/null 2>&1; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg
fi

if ! command -v git >/dev/null 2>&1; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y git
fi

echo "============================================================"
echo "2단계: Python 패키지 설치"
echo "============================================================"

python -m pip install --upgrade pip
python -m pip install --upgrade \
    gdown \
    huggingface_hub \
    ffmpeg-python

echo "============================================================"
echo "3단계: LADA 설치"
echo "============================================================"

if [ ! -d "$LADA_DIR/.git" ]; then
    rm -rf "$LADA_DIR"
    git clone https://github.com/ladaapp/lada.git "$LADA_DIR"
fi

cd "$LADA_DIR"
git pull --ff-only || true
python -m pip install -e ".[nvidia]"

echo "============================================================"
echo "4단계: GPU 확인"
echo "============================================================"

nvidia-smi

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA 빌드:", torch.version.cuda)
print("CUDA 사용 가능:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU를 사용할 수 없습니다.")

print("GPU:", torch.cuda.get_device_name(0))
PY

echo "============================================================"
echo "5단계: 복원 작업 실행"
echo "============================================================"

cd "$SCRIPT_DIR"
python process.py --drive-url "$DRIVE_URL"