#!/usr/bin/env bash
# bash run.sh build          compile everything (no GPU needed)
# bash run.sh test           small genes: CPU check, plus the GPU kernels if there is a GPU
# bash run.sh data chr20     download one chromosome graph and convert it (no GPU needed)
# bash run.sh chr20          the real test on the GPU, 3 random seeds
# SEED=2 bash run.sh chr20   only random seed 2
# KERNELS="odgi original32 group32" bash run.sh chr20   only these kernels
#   Runs that are already in the results file are skipped, so a stopped run can continue.
#   FRESH=1 starts the results file again.
# bash run.sh why chr20      why is it faster? Group sizes 1 to 32, and groups without shared cache lines
# bash run.sh draw chr20     draw the saved layouts again (no GPU needed)
set -euo pipefail
cd "$(dirname "$0")"
CASE="${1:-build}"
URL="https://s3-us-west-2.amazonaws.com/human-pangenomics/pangenomes/freeze/freeze1/pggb/chroms"
SMALL="https://raw.githubusercontent.com/pangenome/odgi/master/test"
# ODGI's own GPU file, and the small Zipf header it uses, at fixed commits.
ODGI="https://raw.githubusercontent.com/pangenome/odgi/fb43f0817d8f3b81ce854f111d6daed8c4c8cbf4/src/cuda"
ZIPF="https://raw.githubusercontent.com/ekg/dirtyzipf/331a2d589aa3077c5b66d4ffe465bb8305c9f613"

# System compiler and linker only: a second linker in the PATH can clash with the system C library.
clean() { env -u LD_LIBRARY_PATH -u LIBRARY_PATH PATH="/usr/bin:$PATH" "$@"; }

# Put the usual driver folders in front, so the real GPU driver is found first.
gpu() { LD_LIBRARY_PATH="$(printf '%s:' /usr/lib/x86_64-linux-gnu /usr/lib64*)${LD_LIBRARY_PATH:-/usr/lib}" "$@"; }

fetch() { [ -s "$2" ] || curl -fsSL "$1" -o "$2"; }

build() {
  clean /usr/bin/g++ -O3 -std=c++17 -fopenmp convert.cpp -o convert
  clean /usr/bin/g++ -O3 -std=c++17 -fopenmp test_group.cpp -o test_group
  local nvcc root lib=""
  nvcc="$(command -v nvcc || ls "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" 2>/dev/null || true)"
  [ -n "$nvcc" ] || { echo "nvcc (the CUDA compiler) was not found"; exit 1; }
  root="$(dirname "$(dirname "$(readlink -f "$nvcc")")")"
  for d in "$root/lib64" "$root/targets/x86_64-linux/lib" "$root/lib"; do
    [ -e "$d/libcudart.so" ] && { lib="$d"; break; }
  done
  [ -n "$lib" ] || { echo "libcudart.so was not found near $nvcc"; exit 1; }
  echo "nvcc: $nvcc"; echo "CUDA libraries: $lib"
  mkdir -p data/odgi
  fetch "$ODGI/layout.cu" data/odgi/layout.cu
  fetch "$ODGI/layout.h" data/odgi/layout.h
  fetch "$ZIPF/dirty_zipfian_int_distribution.h" data/odgi/dirty_zipfian_int_distribution.h
  for p in layout odgi_real; do
    clean "$nvcc" -ccbin /usr/bin/g++ -O3 -std=c++17 -DNDEBUG -Xcompiler -fopenmp -cudart=shared -w \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89 \
      -I. -Ishim $p.cu -o $p -L"$lib" -Xlinker -rpath -Xlinker "$lib"
    if ldd ./$p | grep "not found"; then exit 1; fi
  done
  echo "build ok"
}

has_gpu() { nvidia-smi > /dev/null 2>&1; }

bench() {  # graph name
  local g="$1" name out seed k todo layouts="data/layouts/$1"
  mkdir -p results "$layouts"
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')"
  out="results/${name}_${g}_seeds"
  if [ ! -s "$out.csv" ] || [ -n "${FRESH:-}" ]; then ./layout header > "$out.csv"; fi
  for seed in ${SEED:-1 2 3}; do
    todo=""
    for k in ${KERNELS:-original original32 reuse group group32 odgi}; do
      if grep -q "^$k,$seed," "$out.csv"; then echo "$k seed $seed: already measured"; else todo="$todo $k"; fi
    done
    # ODGI's own kernel is a separate program.
    local ours="${todo// odgi/}"
    if [ -n "$ours" ]; then gpu ./layout "data/$g.bin" "$seed" "$seed" "$layouts" $ours >> "$out.csv"; fi
    if [ "$ours" != "$todo" ]; then
      gpu ./odgi_real "data/$g.bin" "$seed" "$seed" "$layouts" >> "$out.csv" || echo "ODGI's own kernel failed for seed $seed."
    fi
    echo "Seed $seed is saved in $out.csv"
  done
  python3 report.py "$out.csv" | tee "$out.txt"
  # Pictures need the layouts of seed 1 from this machine.
  if [ -s "$layouts/odgi.xy" ] && [ -s "$layouts/group32.xy" ]; then python3 draw.py "$layouts" "$out.png"; fi
}

why() {  # graph name
  local g="$1" out seed k todo
  [ -s "data/$g.bin" ] || { echo "No data yet. Run: bash run.sh data $g"; exit 1; }
  has_gpu || { echo "No GPU found."; exit 1; }
  build
  mkdir -p results data/layouts/why
  out="results/$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')_${g}_why"
  [ -s "$out.csv" ] || ./layout header > "$out.csv"
  for seed in ${SEED:-1 2 3}; do
    todo=""
    for k in size1 scattered size2 size4 group32 size16 size32; do
      if grep -q "^$k,$seed," "$out.csv"; then echo "$k seed $seed: already measured"; else todo="$todo $k"; fi
    done
    if [ -n "$todo" ]; then gpu ./layout "data/$g.bin" "$seed" "$seed" data/layouts/why $todo >> "$out.csv"; fi
  done
  python3 why.py "$out.csv" | tee "$out.txt"
}

mkdir -p data
case "$CASE" in
  build) build ;;
  test)
    build
    for g in DRB1-3123 LPA chr6.C4; do
      fetch "$SMALL/$g.gfa" "data/$g.gfa"
      ./convert "data/$g.bin" < "data/$g.gfa"
      ./test_group "data/$g.bin"
      if has_gpu; then FRESH=1 bench "$g"; fi
    done
    echo "Small genes only prove that the code runs. Ignore their verdicts." ;;
  data)
    g="${2:-chr20}"
    [ -x convert ] || clean /usr/bin/g++ -O3 -std=c++17 -fopenmp convert.cpp -o convert
    df -h .
    curl -fL -C - "$URL/$g.hprc-v1.0-pggb.gfa.gz" -o "data/$g.gfa.gz"
    zcat "data/$g.gfa.gz" | ./convert "data/$g.bin" ;;
  why) why "${2:-chr20}" ;;
  draw)
    for f in results/*_"${2:-chr20}"_seeds.csv; do python3 draw.py "data/layouts/${2:-chr20}" "${f%.csv}.png"; done ;;
  *)
    [ -s "data/$CASE.bin" ] || { echo "No data yet. Run: bash run.sh data $CASE"; exit 1; }
    has_gpu || { echo "No GPU found."; exit 1; }
    build
    bench "$CASE" ;;
esac
