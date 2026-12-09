#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${PYTHON:-python}
root="$PWD/experiments/sat/third_party/pysat_deadline"
[[ ! -f "$root/BUILD_COMPLETE" ]] || exit 0
if [[ ! -d "$root/python_sat-1.9.dev22" ]]; then
 mkdir -p "$root"
 "$py" -m pip download --no-deps --no-binary=:all: python-sat==1.9.dev22 -d "$root"
 tar -xzf "$root/python_sat-1.9.dev22.tar.gz" -C "$root"
fi
cd "$root/python_sat-1.9.dev22"
"$py" - <<'PY'
import sys
sys.path.insert(0,'solvers')
import prepare
prepare.do(['glucose421','maplechrono'])
PY
includes=$("$py" -c 'import sysconfig; print("-I"+sysconfig.get_paths()["include"])')
for kind in baseline patched; do
 mkdir -p "$root/$kind"
 cp -r pysat "$root/$kind/"
 if [[ "$kind" == patched ]]; then
  "$py" - <<'PY'
from pathlib import Path
p=Path('solvers/glucose421/core/Solver.cc');s=p.read_text()
start=s.index('lbool Solver::search(');head=s[:start];tail=s[start:]
anchor='    for(; ;) {'
assert anchor in tail
tail=tail.replace(anchor,anchor+'''
        // Honor external interrupt and conflict/propagation budgets at a safe
        // search boundary, rather than only after a restart/adaptation return.
        if (!withinBudget()) {
            cancelUntil(0);
            return g421l_Undef;
        }
''',1)
p.write_text(head+tail)
PY
  make -C solvers/glucose421
 fi
 g++ -std=c++11 -O3 -DNDEBUG -fPIC -shared $includes -Isolvers -DWITH_GLUCOSE421 -DWITH_MAPLECHRONO solvers/pysolvers.cc \
  -Lsolvers/glucose421 -Lsolvers/maplechrono -lglucose421 -lmaplechrono -o "$root/$kind/pysolvers.so"
done
touch "$root/BUILD_COMPLETE"
