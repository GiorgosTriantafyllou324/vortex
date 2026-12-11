#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=build/feop_area32
name=$1
top=$2
param=$3
lib=/home/geo/vortex/hw/syn/libs/NangateOpenCellLibrary_typical.lib
cat > "$out/$name.ys" <<YS
read_verilog -defer $out/$top.v
chparam $param $top
hierarchy -check -top $top
proc
check -assert
synth -top $top -flatten -noabc
check
 dfflibmap -liberty $lib
abc -liberty $lib
clean
read_liberty -lib $lib
check -assert
tee -o $out/$name.stat stat -liberty $lib
write_json $out/$name.json
YS
/home/geo/tools/yosys/bin/yosys -T -l "$out/$name.log" -s "$out/$name.ys" > "$out/$name.console.log" 2>&1
