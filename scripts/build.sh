#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
(cd "$here" && cargo build --target wasm32-wasip2 --release)
src="$here/target/wasm32-wasip2/release/arrow_compute_typed_component.wasm"
out_dir="$here/build"
mkdir -p "$out_dir"
cp "$src" "$out_dir/arrow-compute-typed.component.wasm"
wasm-tools validate "$out_dir/arrow-compute-typed.component.wasm"
echo "built $out_dir/arrow-compute-typed.component.wasm"
