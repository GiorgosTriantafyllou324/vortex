#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p build/feop_area32
python3 - <<'PYCODE'
from pathlib import Path
s = Path('hw/rtl/tcu/VX_tcu_feop.sv').read_text()
old = "            feop_output [N-1:0] <= '{default:'0};"
if s.count(old) != 1:
    raise SystemExit('Expected exactly one conflicting reset assignment; inspect RTL before proceeding.')
Path('build/feop_area32/VX_tcu_feop.sv').write_text(s.replace(old, '            // Estimation copy: conflicting reset driver removed.'))
PYCODE
bash custom/feop_area32/convert.sh VX_tcu_feop build/feop_area32/VX_tcu_feop.sv
bash custom/feop_area32/convert.sh VX_tcu_feop_accu
