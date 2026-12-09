#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${DIBS_TF_PYTHON:-python}
"$py" -m pip install --disable-pip-version-check --no-cache-dir \
 'tensorflow[and-cuda]==2.15.1' 'tensorflow-probability==0.23.0' \
 'tensorflow-addons==0.23.0' 'typeguard==2.13.3' 'optuna==3.6.1' \
 python-sat networkx matplotlib
