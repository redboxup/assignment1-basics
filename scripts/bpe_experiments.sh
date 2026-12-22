#!/usr/bin/env bash
# =============================================================================
# bpe_experiments.sh: run the BPE timing/profiling experiments, keep raw output
# =============================================================================
#
# Run from the repo root:
#
#   bash scripts/bpe_experiments.sh --dry-run           # print every command, run nothing
#   bash scripts/bpe_experiments.sh                     # all experiments, in order
#   bash scripts/bpe_experiments.sh verify baseline     # only some experiments
#
# Experiments (default order):
#   prep      write OWT-train prefixes (2M ... 8G) to data/owt_prefix/, once
#   verify    all impls on the 2 MiB prefix, vocab 1k: do they learn the same merges?
#   baseline  TS-valid: all impls at vocab 1k (3 repeats, minbpe 1),
#             the 4 faster impls at vocab 10k (3 repeats)
#   profile   py-spy (speedscope) + memray, one run per impl, vocab 1k, TS-valid
#             (minbpe on the 2 MiB prefix)
#   workers   optimalbpe on TS-train, vocab 10k, -c 36, -w 1 2 4 8 16 18 32
#   scale     OWT prefixes 2M ... full file, vocab 1k; slow impls stop early
#             (partial = 20 merges, to extrapolate) or are skipped (would run out of memory)
#
# Each run gets its own folder under $OUT (default results/bpe_experiments):
#   cmd.txt  stdout.log  stderr.log  time.txt (/usr/bin/time -v)  exit_code
#   + profile.speedscope.json (py-spy) or mem.bin* and reports (memray)
# Runs with --verbose print one line per merge, prefixed with seconds since
# training started, so stdout.log also gives pretokenisation time and per-merge cost.
#
# A run whose exit_code is 0 is skipped next time, so rerunning resumes.
# Delete a run's folder to redo it. Nothing is parsed here: analyse time.txt and
# stdout.log afterwards in Python.
#
# Settings can be overridden from the environment, e.g. TIMEOUT=3600 W=8 bash ...
# =============================================================================

set -uo pipefail

# ---------------------------------- config -----------------------------------

PY="${PY:-.venv/bin/python}"
PYSPY="${PYSPY:-py-spy}"
RUN_BPE="scripts/run_bpe.py"
OUT="${OUT:-results/bpe_experiments}"
TIMEOUT="${TIMEOUT:-14400}"          # seconds per run (4 h); 0 = no limit
MEM_RESERVE_GB="${MEM_RESERVE_GB:-20}"
W="${W:-16}"                         # workers for parallel impls (and min chunks)

IMPLS=(minbpe frequencybpe parallelbpe incrementalbpe optimalbpe)
FAST_IMPLS=(frequencybpe parallelbpe incrementalbpe optimalbpe)

TS_VALID="data/TinyStoriesV2-GPT4-valid.txt"
TS_TRAIN="data/TinyStoriesV2-GPT4-train.txt"
OWT_TRAIN="data/owt-train.txt"
PREFIX_DIR="data/owt_prefix"
PREFIX_SIZES=(2M 8M 32M 128M 512M 2G 8G)
SCALE_SIZES=("${PREFIX_SIZES[@]}" full)

SCALE_VOCAB=1000
PARTIAL_VOCAB=277                    # 256 bytes + 1 special token + 20 merges
WORKER_SWEEP=(1 2 4 8 16 18 32)
WORKER_SWEEP_CHUNKS=36

# Peak memory per corpus byte for the serial impls (measured on TS-valid).
MEM_PER_BYTE_minbpe=65
MEM_PER_BYTE_frequencybpe=25

# Which runs the scale experiment does: full | partial | skip
scale_mode() { # impl size
  case "$1:$2" in
    minbpe:2M|minbpe:8M|minbpe:32M) echo full ;;
    minbpe:128M|minbpe:512M)        echo partial ;;
    minbpe:*)                       echo skip ;;
    frequencybpe:2G)                echo partial ;;
    frequencybpe:8G|frequencybpe:full) echo skip ;;
    *)                              echo full ;;
  esac
}

# ------------------------------- arguments -----------------------------------

ALL_EXPERIMENTS=(prep verify baseline profile workers scale)
DRY_RUN=0
EXPERIMENTS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    --help|-h) sed -n '2,/^# =====/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    prep|verify|baseline|profile|workers|scale) EXPERIMENTS+=("$arg") ;;
    *) echo "Unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done
((${#EXPERIMENTS[@]})) || EXPERIMENTS=("${ALL_EXPERIMENTS[@]}")

# --------------------------------- helpers -----------------------------------

LOG="$OUT/experiments.log"
log() {
  local line; printf -v line '[%(%Y-%m-%d %H:%M:%S)T] %s' -1 "$*"
  if ((DRY_RUN)); then echo "$line"; else echo "$line" | tee -a "$LOG"; fi
}

trap 'log "Interrupted. Rerun the same command to resume."; exit 130' INT TERM

corpus() { [[ "$1" == full ]] && echo "$OWT_TRAIN" || echo "$PREFIX_DIR/owt_$1.txt"; }
file_bytes() { stat -c %s "$1" 2>/dev/null || echo 0; }
is_serial() { [[ "$1" == minbpe || "$1" == frequencybpe ]]; }

# Default -w/-c for an impl and file: serial impls ignore them (1/1);
# parallel impls use W workers and chunks of at most 512 MiB.
default_wc() { # impl file -> "w c"
  if is_serial "$1"; then echo "1 1"; return; fi
  local bytes chunk=$((512 * 1024 * 1024)) c
  bytes=$(file_bytes "$2")
  c=$(( (bytes + chunk - 1) / chunk ))
  ((c < W)) && c=$W
  echo "$W $c"
}

# Rough peak memory in bytes. Parallel: the estimator in run_bpe.py (6x chunk per worker).
mem_needed() { # impl bytes w c
  local per="MEM_PER_BYTE_$1"
  if [[ -n "${!per:-}" ]]; then echo $(( ${!per} * $2 ))
  else echo $(( $3 * 6 * (($2 + $4 - 1) / $4) )); fi
}
mem_budget() { awk -v r="$MEM_RESERVE_GB" '/MemAvailable/ { printf "%d\n", $2 * 1024 - r * 1024^3 }' /proc/meminfo; }

# run NAME WRAP ARGS...   WRAP: plain | pyspy | memray; ARGS go to run_bpe.py
run() {
  local name=$1 wrap=$2; shift 2
  local dir="$OUT/$name" cmd=()
  case "$wrap" in
    plain)  cmd=("$PY" "$RUN_BPE" "$@") ;;
    pyspy)  local p; read -ra p <<< "$PYSPY"
            cmd=("${p[@]}" record --format speedscope --subprocesses
                 -o "$dir/profile.speedscope.json" -- "$PY" "$RUN_BPE" "$@") ;;
    memray) cmd=("$PY" -m memray run --follow-fork -f -o "$dir/mem.bin" "$RUN_BPE" "$@") ;;
  esac
  local full=(/usr/bin/time -v -o "$dir/time.txt")
  ((TIMEOUT > 0)) && full+=(timeout -s INT -k 60 "$TIMEOUT")
  full+=("${cmd[@]}")

  if ((DRY_RUN)); then echo "  $name: $(printf '%q ' "${cmd[@]}")"; return 0; fi
  if [[ -f "$dir/exit_code" && "$(<"$dir/exit_code")" == 0 ]]; then log "skip (done)  $name"; return 0; fi

  rm -rf "$dir"; mkdir -p "$dir"
  printf '%q ' "${full[@]}" > "$dir/cmd.txt"; echo >> "$dir/cmd.txt"
  log "run          $name"
  "${full[@]}" > "$dir/stdout.log" 2> "$dir/stderr.log"
  local rc=$?
  echo "$rc" > "$dir/exit_code"
  local wall rss
  wall=$(awk -F': ' '/Elapsed \(wall clock\)/ { print $NF }' "$dir/time.txt" 2>/dev/null)
  rss=$(awk -F': ' '/Maximum resident set size/ { printf "%.2f GiB", $NF / 1024^2 }' "$dir/time.txt" 2>/dev/null)
  log "  -> exit $rc, wall ${wall:-?}, max RSS ${rss:-?}$( ((rc == 124)) && echo ' (TIMEOUT)')"
  ((rc != 0)) && log "     see $dir/stderr.log"
  return 0
}

# bpe NAME WRAP IMPL FILE VOCAB W C [EXTRA...]: checks the file and memory, then runs.
bpe() {
  local name=$1 wrap=$2 impl=$3 file=$4 vocab=$5 w=$6 c=$7; shift 7
  if ((!DRY_RUN)); then
    if [[ ! -f "$file" ]]; then log "skip (no file $file)  $name"; return; fi
    local need budget
    need=$(mem_needed "$impl" "$(file_bytes "$file")" "$w" "$c")
    budget=$(mem_budget)
    if ((need > budget)); then
      log "skip (needs ~$((need / 1024**3)) GiB, budget $((budget / 1024**3)) GiB)  $name"; return
    fi
  fi
  run "$name" "$wrap" "$file" -i "$impl" -v "$vocab" -w "$w" -c "$c" "$@"
}

preflight() {
  [[ -x "$PY" ]] || { echo "Python not found at $PY (run from the repo root)" >&2; exit 1; }
  [[ -x /usr/bin/time ]] || { echo "/usr/bin/time missing (install 'time')" >&2; exit 1; }
  command -v timeout > /dev/null || { echo "timeout (coreutils) missing" >&2; exit 1; }
  if [[ " ${EXPERIMENTS[*]} " == *" profile "* ]]; then
    local p; read -ra p <<< "$PYSPY"
    command -v "${p[-1]}" > /dev/null || { echo "py-spy not found (set PYSPY=...)" >&2; exit 1; }
    "$PY" -c "import memray" 2> /dev/null || { echo "memray not importable from $PY" >&2; exit 1; }
  fi
}

sysinfo() {
  mkdir -p "$OUT/system"
  {
    echo "date: $(date -Iseconds)"; echo "args: $*"; echo "experiments: ${EXPERIMENTS[*]}"
    echo "git: $(git rev-parse HEAD 2>/dev/null)"; git status --short 2>/dev/null
    echo; "$PY" --version; nproc --all; lscpu | grep -E 'Model name|Core|Socket'; free -g
    echo; echo "TIMEOUT=$TIMEOUT W=$W MEM_RESERVE_GB=$MEM_RESERVE_GB"
  } > "$OUT/system/$(date +%Y%m%d-%H%M%S).txt" 2>&1
}

# ------------------------------- experiments ---------------------------------

exp_prep() {
  log "== prep: OWT prefixes ${PREFIX_SIZES[*]} -> $PREFIX_DIR"
  local cmd=("$PY" scripts/make_owt_prefixes.py "$OWT_TRAIN" "$PREFIX_DIR" "${PREFIX_SIZES[@]}")
  if ((DRY_RUN)); then echo "  $(printf '%q ' "${cmd[@]}")"; return; fi
  "${cmd[@]}" 2>&1 | tee -a "$LOG"
}

exp_verify() {
  log "== verify: all impls, 2 MiB prefix, vocab $SCALE_VOCAB"
  local file impl
  file=$(corpus 2M)
  for impl in "${IMPLS[@]}"; do
    bpe "verify/$impl" plain "$impl" "$file" "$SCALE_VOCAB" $(default_wc "$impl" "$file") \
      -o "$OUT/verify/$impl/merges.pkl"
  done
  ((DRY_RUN)) && return
  "$PY" - "$OUT/verify" "${IMPLS[@]}" <<'EOF' 2>&1 | tee "$OUT/verify/summary.txt" | tee -a "$LOG"
import pickle, sys
from pathlib import Path
out, impls = Path(sys.argv[1]), sys.argv[2:]
ref_impl = impls[-1]
load = lambda i: pickle.load(open(out / i / "merges.pkl", "rb"))
ref = load(ref_impl)
print(f"reference: {ref_impl}")
for impl in impls:
    if not (out / impl / "merges.pkl").exists():
        print(f"{impl:16s} missing"); continue
    r = load(impl)
    m, rm = r["merges"], ref["merges"]
    diff = next((i for i, (a, b) in enumerate(zip(m, rm)) if a != b), None)
    if diff is None and len(m) != len(rm):
        diff = min(len(m), len(rm))
    print(f"{impl:16s} merges={len(m):5d} same_merges={diff is None!s:5s} "
          f"same_vocab={r['vocab'] == ref['vocab']!s:5s} first_diff={diff}")
EOF
}

exp_baseline() {
  log "== baseline: TS-valid, all impls at vocab 1000, fast impls at vocab 10000"
  local rep impl
  for rep in 1 2 3; do
    for impl in "${IMPLS[@]}"; do   # impls interleaved so drift affects all equally
      [[ "$impl" == minbpe ]] && ((rep > 1)) && continue
      bpe "baseline/v1000/$impl/r$rep" plain "$impl" "$TS_VALID" 1000 \
        $(default_wc "$impl" "$TS_VALID") --verbose
    done
  done
  for rep in 1 2 3; do
    for impl in "${FAST_IMPLS[@]}"; do
      bpe "baseline/v10000/$impl/r$rep" plain "$impl" "$TS_VALID" 10000 \
        $(default_wc "$impl" "$TS_VALID") --verbose
    done
  done
}

exp_profile() {
  log "== profile: py-spy + memray per impl, vocab 1000"
  local impl file b
  for impl in "${IMPLS[@]}"; do
    file=$TS_VALID
    [[ "$impl" == minbpe ]] && file=$(corpus 2M)
    bpe "profile/pyspy/$impl" pyspy "$impl" "$file" 1000 $(default_wc "$impl" "$file")
    bpe "profile/memray/$impl" memray "$impl" "$file" 1000 $(default_wc "$impl" "$file")
    ((DRY_RUN)) && continue
    # memray reports: main process (mem.bin) and each forked worker (mem.bin.<pid>)
    for b in "$OUT/profile/memray/$impl"/mem.bin "$OUT/profile/memray/$impl"/mem.bin.*; do
      [[ -f "$b" && "$b" != *.html && "$b" != *.txt ]] || continue
      [[ -f "$b.summary.txt" ]] && continue
      "$PY" -m memray summary "$b" > "$b.summary.txt" 2>> "$OUT/profile/memray/$impl/reports.log"
      "$PY" -m memray flamegraph --temporal -f -o "$b.temporal.html" "$b" > /dev/null 2>> "$OUT/profile/memray/$impl/reports.log"
    done
  done
}

exp_workers() {
  log "== workers: optimalbpe, TS-train, vocab 10000, -c $WORKER_SWEEP_CHUNKS, -w ${WORKER_SWEEP[*]}"
  local w
  for w in "${WORKER_SWEEP[@]}"; do
    bpe "workers/optimalbpe/w$w" plain optimalbpe "$TS_TRAIN" 10000 "$w" "$WORKER_SWEEP_CHUNKS" --verbose
  done
}

exp_scale() {
  log "== scale: OWT prefixes ${SCALE_SIZES[*]}, vocab $SCALE_VOCAB (partial = vocab $PARTIAL_VOCAB)"
  local size impl mode vocab reps rep file
  for size in "${SCALE_SIZES[@]}"; do       # smallest first
    file=$(corpus "$size")
    for impl in "${IMPLS[@]}"; do
      mode=$(scale_mode "$impl" "$size")
      case "$mode" in
        skip)    log "skip (planned, would run out of memory)  scale/$size/$impl"; continue ;;
        partial) vocab=$PARTIAL_VOCAB ;;
        full)    vocab=$SCALE_VOCAB ;;
      esac
      reps=1
      case "$size" in 2M|8M|32M|128M) [[ "$impl" != minbpe ]] && reps=3 ;; esac
      for ((rep = 1; rep <= reps; rep++)); do
        bpe "scale/$size/$impl/v$vocab/r$rep" plain "$impl" "$file" "$vocab" \
          $(default_wc "$impl" "$file") --verbose
      done
    done
  done
}

# ---------------------------------- main -------------------------------------

preflight
if ((DRY_RUN)); then
  log "Dry run: commands only (sizes of prefixes not yet written count as 0 for -c)"
else
  mkdir -p "$OUT"; sysinfo "$@"
fi
log "Experiments: ${EXPERIMENTS[*]} -> $OUT"
for e in "${EXPERIMENTS[@]}"; do "exp_$e"; done
log "Done."
