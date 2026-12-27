#!/usr/bin/env bash
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y python3-numpy
python3 - <<'PY'
import numpy
print("numpy", numpy.__version__)
PY
