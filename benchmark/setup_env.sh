#!/usr/bin/env bash
# GPU environment of the final pipeline (Linux + CUDA 12.4), built with uv:
#   Python 3.11, torch 2.4.0 cu124, DGL 2.4.0, GADBench @ f9aa021, xgboost >= 2, vaderSentiment.
# DGL has no wheels for Python 3.13, so the GPU env uses Python 3.11.
# Run from the repository root:  bash benchmark/setup_env.sh
set -e
cd "$(dirname "$0")/.."
UV=${UV:-uv}
[ -x .venv-gpu/bin/python ] || $UV venv --python 3.11 .venv-gpu
PY=.venv-gpu/bin/python
$UV pip install --python $PY torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
$UV pip install --python $PY -r requirements.txt
SITE=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
PKG=/tmp/dgl-2.4.0-cu124-py311.tar.bz2
[ -f $PKG ] || curl -L -o $PKG https://conda.anaconda.org/dglteam/label/th24_cu124/linux-64/dgl-2.4.0.th24.cu124-py311_0.tar.bz2
mkdir -p /tmp/dglx && tar -xjf $PKG -C /tmp/dglx lib/python3.11/site-packages && cp -r /tmp/dglx/lib/python3.11/site-packages/* "$SITE"/
$PY -c "import dgl, torch; print('dgl', dgl.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
[ -d GADBench ] || git clone -q https://github.com/squareRoot3/GADBench GADBench
git -C GADBench checkout -q f9aa021ce9b6c6580427fb633b596843be76ddc6
echo SETUP_DONE
