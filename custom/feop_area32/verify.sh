#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=build/feop_area32
name=$1
top=$2
lib=/home/geo/vortex/hw/syn/libs/NangateOpenCellLibrary_typical.lib
/home/geo/tools/yosys/bin/yosys -T -l "$out/$name.verify.log" -p "read_json $out/$name.json; read_liberty -lib -nooverwrite $lib; hierarchy -check -top $top; check -assert; stat -liberty $lib" > "$out/$name.verify.console.log" 2>&1
