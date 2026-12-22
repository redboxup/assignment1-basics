#!/usr/bin/env bash
# =============================================================================
# bpe_experiments.sh: collect raw profiling data for several BPE implementations
# =============================================================================
#
# Runs scripts/run_bpe.py once per implementation (and per setting) under
# /usr/bin/time -v, py-spy and memray, and stores everything raw so you can
# analyse and plot it later. Nothing is summarised or thrown away.
#
# Put this file in scripts/ and run it from the repo root:
#
#   bash scripts/bpe_experiments.sh --dry-run          # print the plan, run nothing
#   bash scripts/bpe_experiments.sh --quick            # small smoke test first
#   bash scripts/bpe_experiments.sh                    # everything
#   bash scripts/bpe_experiments.sh baseline vocab     # only some experiments
#   RUN_ID=20261222-0630 bash scripts/bpe_experiments.sh   # resume a run
#
# Experiments (run in this order with "all", the default):
#   sysinfo   hardware, versions, git commit, dataset sizes, --estimate output
#   verify    do all implementations learn the same merges? (hashes + pickles)
#   baseline  every impl x BASELINE_DATASETS, REPEATS times, /usr/bin/time -v
#   profile   py-spy (raw, speedscope, chrometrace, flamegraph) per impl
#   memray    memray capture per impl (main + worker files) + reports
#   vocab     time vs vocab size (number of merges) per impl
#   workers   parallel scaling: vary -w, fixed -c (PARALLEL_IMPLS only)
#   chunks    vary -c, fixed -w (PARALLEL_IMPLS only)
#   scale     time vs corpus size, all 4 files, fixed vocab (slowest, last)
#
# Switching implementations: run_bpe.py imports one module. For each impl
# this script writes a copy of run_bpe.py into results/<run>/variants/ with
# only that import line changed. The copy drops keyword arguments the impl
# doesn't accept (e.g. num_workers for a serial version), so all 5 versions
# run through the same script. Your run_bpe.py is never modified.
#
# Output layout (results/<RUN_ID>/):
#   runs.csv                 one row per run: params, status, time -v numbers
#   experiments.log          what ran, when
#   config.txt, system/      exact settings and machine info
#   variants/                the run_bpe copies that actually ran
#   tools/                   helper Python files used for sampling
#   <exp>/<kind>/<impl>/<dataset>_v<vocab>_w<w>_c<c>_r<rep>/
#       cmd.txt              exact command
#       stdout.log stderr.log
#       time.txt             raw /usr/bin/time -v output
#       timeline.csv         (time runs) per-process RSS/CPU every SAMPLE_INTERVAL s
#       profile.*            (profile runs) py-spy output
#       mem.bin, mem.bin.<pid>, *.stats.json, *.summary.txt,
#       *.temporal.html, *.snapshots.csv   (memray runs)
#       status               ok | timeout | failed | skipped
#
# Notes on the numbers:
#   * "Maximum resident set size" in time -v is the peak of the LARGEST single
#     process, not the sum over workers. timeline.csv has every process, so
#     summing rss_bytes per t_s gives the whole-tree memory curve
#     (runs.csv column peak_tree_rss_kb does this for you). Forked workers
#     share pages, so that sum overestimates a little.
#   * Each run reads the input once beforehand (files up to WARM_MAX_BYTES)
#     so every run starts with a warm page cache.
#   * memray may print "Invalid record type" for worker files when the pool
#     kills its workers at exit. The reports are still written; ignore it.
#   * Add results/ to .gitignore. memray .bin files can be large.
#   * Runs that hit TIMEOUT are stored with status=timeout. In "scale", an
#     impl that times out on one file is skipped on the bigger files.
# =============================================================================

set -uo pipefail

# =========================== CONFIG: edit this block ===========================

PY="${PY:-.venv/bin/python}"
RUN_BPE="${RUN_BPE:-scripts/run_bpe.py}"

# Package that holds your implementations, and the module names inside it,
# in story order (minimal -> fastest). Rename these to your real modules.
IMPL_PACKAGE="${IMPL_PACKAGE:-cs336_basics.bpe}"
IMPLS=(${IMPLS:-bpe_v1_minimal bpe_v2_freq bpe_v3_parallel bpe_v4_incremental optimalbpe})
# The implementations that parallelise pretokenisation (for workers/chunks).
PARALLEL_IMPLS=(${PARALLEL_IMPLS:-bpe_v3_parallel bpe_v4_incremental optimalbpe})

# Datasets: key -> path, key -> vocab size you'd really train with.
declare -A DATA=(
  [ts_valid]="data/TinyStoriesV2-GPT4-valid.txt"
  [owt_valid]="data/owt_valid.txt"
  [ts_train]="data/TinyStoriesV2-GPT4-train.txt"
  [owt_train]="data/owt_train.txt"
)
declare -A REAL_VOCAB=( [ts_valid]=10000 [ts_train]=10000 [owt_valid]=32000 [owt_train]=32000 )

# Default parallel settings, kept the same across experiments.
W="${W:-4}"
C="${C:-8}"
REPEATS="${REPEATS:-3}"              # repeats for timed experiments
SPECIAL_TOKEN="<|endoftext|>"

# baseline
BASELINE_DATASETS=(${BASELINE_DATASETS:-ts_valid owt_valid})

# profile + memray (one run each per impl)
PROFILE_DATASET="${PROFILE_DATASET:-ts_valid}"
PYSPY="${PYSPY:-py-spy}"             # e.g. PYSPY="sudo py-spy" if ptrace is blocked
PYSPY_RATE="${PYSPY_RATE:-100}"      # samples/second
PYSPY_FORMATS=(${PYSPY_FORMATS:-raw speedscope chrometrace flamegraph})

# vocab sweep
VOCAB_DATASET="${VOCAB_DATASET:-ts_valid}"
VOCAB_SWEEP=(${VOCAB_SWEEP:-500 1000 2000 5000 10000 20000 32000})

# workers / chunks sweeps
SWEEP_DATASET="${SWEEP_DATASET:-owt_valid}"
WORKER_SWEEP=(${WORKER_SWEEP:-1 2 4 8 16})
WORKER_SWEEP_CHUNKS="${WORKER_SWEEP_CHUNKS:-16}"
CHUNK_SWEEP=(${CHUNK_SWEEP:-4 8 16 32 64})
CHUNK_SWEEP_WORKERS="${CHUNK_SWEEP_WORKERS:-4}"
SWEEP_VOCAB="${SWEEP_VOCAB:-}"       # empty = REAL_VOCAB of SWEEP_DATASET

# scale (corpus size), smallest file first
SCALE_DATASETS=(${SCALE_DATASETS:-ts_valid owt_valid ts_train owt_train})
SCALE_VOCAB="${SCALE_VOCAB:-10000}"  # fixed so only data size changes
SCALE_REPEATS="${SCALE_REPEATS:-1}"

# verify
VERIFY_DATASET="${VERIFY_DATASET:-ts_valid}"
VERIFY_VOCAB="${VERIFY_VOCAB:-2000}"

# general
TIMEOUT="${TIMEOUT:-7200}"           # seconds per run; 0 = no limit
SAMPLE="${SAMPLE:-1}"                # 1 = record timeline.csv on timed runs
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.2}"
WARM_MAX_BYTES="${WARM_MAX_BYTES:-4294967296}"
RESULTS_ROOT="${RESULTS_ROOT:-results/bpe_experiments}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"

# ============================ end of CONFIG ====================================

ALL_EXPERIMENTS=(sysinfo verify baseline profile memray vocab workers chunks scale)
DRY_RUN=0
EXPERIMENTS=()

usage() { sed -n '2,/^# =====.*$/p' "$0" | sed -n '1,40p' | sed 's/^# \{0,1\}//'; }

while (($#)); do
  case "$1" in
    --dry-run|-n) DRY_RUN=1 ;;
    --quick|-q)
      REPEATS=1; SCALE_REPEATS=1
      BASELINE_DATASETS=(ts_valid); SWEEP_DATASET=ts_valid
      SCALE_DATASETS=(ts_valid owt_valid)
      VOCAB_SWEEP=(500 1000 2000); WORKER_SWEEP=(1 2 4); CHUNK_SWEEP=(4 8)
      WORKER_SWEEP_CHUNKS=8; PYSPY_FORMATS=(raw); VERIFY_VOCAB=500
      TIMEOUT=900; RUN_ID="quick-${RUN_ID}" ;;
    --help|-h) usage; exit 0 ;;
    all) EXPERIMENTS+=("${ALL_EXPERIMENTS[@]}") ;;
    sysinfo|verify|baseline|profile|memray|vocab|workers|chunks|scale) EXPERIMENTS+=("$1") ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
((${#EXPERIMENTS[@]})) || EXPERIMENTS=("${ALL_EXPERIMENTS[@]}")
# sysinfo is cheap and makes every result folder self-describing.
[[ " ${EXPERIMENTS[*]} " == *" sysinfo "* ]] || EXPERIMENTS=(sysinfo "${EXPERIMENTS[@]}")

OUT="${RESULTS_ROOT}/${RUN_ID}"
# A dry run works in a throwaway folder so it can never touch real results.
((DRY_RUN)) && OUT="$(mktemp -d)"
mkdir -p "$OUT"/{variants,tools,system}
RUNS_CSV="$OUT/runs.csv"
LOG="$OUT/experiments.log"
CSV_HEADER="run_id,experiment,kind,impl,dataset,file_bytes,vocab,workers,chunks,rep,status,exit_code,wall_s,user_s,sys_s,cpu_pct,max_rss_kb,major_faults,minor_faults,vol_ctx_switches,invol_ctx_switches,peak_tree_rss_kb,started_at,dir"
[[ -f "$RUNS_CSV" ]] || echo "$CSV_HEADER" > "$RUNS_CSV"

log() { printf '[%(%Y-%m-%d %H:%M:%S)T] %s\n' -1 "$*" | tee -a "$LOG"; }
die() { log "ERROR: $*"; exit 1; }

PLANNED=0
CUR_PID=""

on_interrupt() {
  trap - INT TERM
  log "Interrupted. Finished runs are kept in $OUT. Resume with: RUN_ID=$RUN_ID bash $0 ${EXPERIMENTS[*]}"
  if [[ -n "$CUR_PID" ]]; then
    # timeout(1) runs its command in its own process group, so forward the signal.
    for p in $(pgrep -P "$CUR_PID" 2>/dev/null); do kill -INT -- "-$p" 2>/dev/null || kill -INT "$p" 2>/dev/null; done
    kill -INT "$CUR_PID" 2>/dev/null
    wait "$CUR_PID" 2>/dev/null
  fi
  exit 130
}
trap on_interrupt INT TERM

# ------------------------------ helper files ----------------------------------

write_tools() {
cat > "$OUT/tools/make_variant.py" <<'PYEOF'
"""Copy run_bpe.py, swapping its run_train_bpe import for another module."""
import re
import sys

src, package, impl, out = sys.argv[1:]
text = open(src).read()
pattern = re.compile(r"^from\s+[\w.]+\s+import\s+run_train_bpe\s*$", re.M)
shim = f'''from {package}.{impl} import run_train_bpe as _impl_run_train_bpe  # bpe_experiments variant
import inspect as _inspect


def run_train_bpe(**kwargs):
    """Call {impl}.run_train_bpe, dropping keyword arguments it doesn't accept."""
    params = _inspect.signature(_impl_run_train_bpe).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        kwargs = {{k: v for k, v in kwargs.items() if k in params}}
    return _impl_run_train_bpe(**kwargs)
'''
new, n = pattern.subn(lambda _m: shim, text, count=1)
if n != 1:
    sys.exit(f"Could not find a 'from ... import run_train_bpe' line in {src}")
open(out, "w").write(new)
PYEOF

cat > "$OUT/tools/sampler.py" <<'PYEOF'
"""Sample RSS and CPU of a process tree until the root exits (long-format CSV)."""
import csv
import sys
import time

import psutil

root_pid, out_path, interval = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
try:
    root = psutil.Process(root_pid)
except psutil.NoSuchProcess:
    sys.exit(0)

seen = {}
t0 = time.monotonic()
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t_s", "pid", "ppid", "rss_bytes", "vms_bytes", "cpu_pct",
                "num_threads", "status", "name"])
    while True:
        try:
            if root.status() == psutil.STATUS_ZOMBIE:
                break
            procs = [root] + root.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        t = time.monotonic() - t0
        for p in procs:
            try:
                if p.pid not in seen:
                    seen[p.pid] = p
                    p.cpu_percent(None)          # first call primes the counter
                q = seen[p.pid]
                with q.oneshot():
                    mem = q.memory_info()
                    w.writerow([f"{t:.3f}", q.pid, q.ppid(), mem.rss, mem.vms,
                                f"{q.cpu_percent(None):.1f}", q.num_threads(),
                                q.status(), q.name()])
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        f.flush()
        time.sleep(interval)
PYEOF

cat > "$OUT/tools/memray_snapshots.py" <<'PYEOF'
"""Dump memray's memory-over-time series (time, rss, heap) to CSV."""
import csv
import sys

from memray import FileReader

src, out = sys.argv[1:]
reader = FileReader(src)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time", "rss_bytes", "heap_bytes"])
    for s in reader.get_memory_snapshots():
        w.writerow([s.time, s.rss, s.heap])
PYEOF

cat > "$OUT/tools/verify.py" <<'PYEOF'
"""Train with one implementation and store its merges/vocab plus hashes.

usage: verify.py run MODULE PATH VOCAB WORKERS CHUNKS SPECIAL OUT_PREFIX
       verify.py compare OUT_DIR
"""
import glob
import hashlib
import importlib
import inspect
import json
import os
import pickle
import sys
import time


def run(module, path, vocab_size, workers, chunks, special, prefix):
    fn = importlib.import_module(module).run_train_bpe
    kwargs = dict(input_path=path, vocab_size=int(vocab_size),
                  special_tokens=[special], num_workers=int(workers),
                  num_chunks=int(chunks), verbose=False)
    params = inspect.signature(fn).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    start = time.perf_counter()
    vocab, merges = fn(**kwargs)
    seconds = time.perf_counter() - start
    merges = [tuple(m) for m in merges]
    vocab_items = sorted(vocab.items())
    with open(prefix + ".pkl", "wb") as f:
        pickle.dump({"merges": merges, "vocab": dict(vocab_items)}, f)
    info = {
        "module": module,
        "seconds": seconds,
        "n_merges": len(merges),
        "vocab_len": len(vocab_items),
        "merges_sha256": hashlib.sha256(pickle.dumps(merges, protocol=4)).hexdigest(),
        "vocab_sha256": hashlib.sha256(pickle.dumps(vocab_items, protocol=4)).hexdigest(),
    }
    with open(prefix + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


def compare(out_dir):
    infos = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        if os.path.basename(p) == "summary.json":
            continue
        with open(p) as f:
            infos.append(json.load(f))
    if not infos:
        print("no verify results")
        return
    ref = infos[-1]  # last impl in story order = your optimised one
    ref_merges = pickle.load(open(os.path.join(out_dir, ref["module"].split(".")[-1] + ".pkl"), "rb"))["merges"]
    rows = []
    for info in infos:
        name = info["module"].split(".")[-1]
        merges = pickle.load(open(os.path.join(out_dir, name + ".pkl"), "rb"))["merges"]
        first_diff = next((i for i, (a, b) in enumerate(zip(merges, ref_merges)) if a != b), None)
        if first_diff is None and len(merges) != len(ref_merges):
            first_diff = min(len(merges), len(ref_merges))
        rows.append({**info, "same_merges_as_ref": info["merges_sha256"] == ref["merges_sha256"],
                     "same_vocab_as_ref": info["vocab_sha256"] == ref["vocab_sha256"],
                     "first_differing_merge": first_diff})
        print(f"{name:30s} merges={info['n_merges']:6d} same_merges={rows[-1]['same_merges_as_ref']!s:5s} "
              f"same_vocab={rows[-1]['same_vocab_as_ref']!s:5s} first_diff={first_diff}")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"reference": ref["module"], "results": rows}, f, indent=2)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2])
    else:
        sys.exit(__doc__)
PYEOF
}

# --------------------------------- checks -------------------------------------

file_bytes() { stat -c %s "$1" 2>/dev/null || echo ""; }

preflight() {
  [[ -x "$PY" ]] || die "Python not found at $PY (run from the repo root, or set PY=...)"
  [[ -f "$RUN_BPE" ]] || die "$RUN_BPE not found (run from the repo root, or set RUN_BPE=...)"
  [[ -x /usr/bin/time ]] || die "/usr/bin/time is missing (install the 'time' package)"
  if ((TIMEOUT > 0)); then command -v timeout >/dev/null || die "timeout (coreutils) is missing"; fi
  "$PY" -c "import psutil" 2>/dev/null || die "psutil is not importable from $PY"

  local want=" ${EXPERIMENTS[*]} "
  if [[ "$want" == *" profile "* ]]; then
    read -ra _pyspy <<< "$PYSPY"
    # Fall back to a py-spy installed in the venv next to $PY.
    if ! command -v "${_pyspy[-1]}" >/dev/null && [[ -x "$(dirname "$PY")/py-spy" ]]; then
      _pyspy[-1]="$(dirname "$PY")/py-spy"; PYSPY="${_pyspy[*]}"
    fi
    command -v "${_pyspy[-1]}" >/dev/null || die "py-spy not found (set PYSPY=..., or skip 'profile')"
  fi
  if [[ "$want" == *" memray "* ]]; then
    "$PY" -c "import memray" 2>/dev/null || die "memray not importable from $PY (uv add --dev memray)"
  fi

  # Drop implementations that don't import, rather than failing 100 runs later.
  local ok=() impl
  for impl in "${IMPLS[@]}"; do
    if "$PY" -c "import importlib, sys; importlib.import_module(sys.argv[1]).run_train_bpe" "$IMPL_PACKAGE.$impl" 2>>"$LOG"; then
      ok+=("$impl")
    else
      log "WARNING: $IMPL_PACKAGE.$impl has no importable run_train_bpe; skipping it (details in $LOG)"
    fi
  done
  ((${#ok[@]})) || die "None of IMPLS could be imported. Edit IMPLS in the CONFIG block."
  IMPLS=("${ok[@]}")
  local pok=() p
  for p in "${PARALLEL_IMPLS[@]}"; do [[ " ${IMPLS[*]} " == *" $p "* ]] && pok+=("$p"); done
  PARALLEL_IMPLS=(${pok[@]+"${pok[@]}"})

  local key
  for key in "${!DATA[@]}"; do
    [[ -f "${DATA[$key]}" ]] || log "WARNING: dataset $key (${DATA[$key]}) not found; its runs will be skipped"
  done

  for impl in "${IMPLS[@]}"; do
    "$PY" "$OUT/tools/make_variant.py" "$RUN_BPE" "$IMPL_PACKAGE" "$impl" "$OUT/variants/run_bpe_${impl}.py" \
      || die "could not create the run_bpe variant for $impl"
  done
}

# ---------------------------- running one case --------------------------------

parse_time() {
  if [[ ! -s "$1" ]]; then echo ",,,,,,,,"; return; fi
  awk -F': ' '
    /Elapsed \(wall clock\) time/ { n = split($NF, a, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + a[i]; wall = s }
    /User time \(seconds\)/        { user = $NF }
    /System time \(seconds\)/      { sys = $NF }
    /Percent of CPU this job got/  { cpu = $NF; sub(/%/, "", cpu) }
    /Maximum resident set size/    { rss = $NF }
    /Major \(requiring I\/O\)/     { maj = $NF }
    /Minor \(reclaiming a frame\)/ { mnr = $NF }
    /Voluntary context switches/   { vcs = $NF }
    /Involuntary context switches/ { ics = $NF }
    END { printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n", wall, user, sys, cpu, rss, maj, mnr, vcs, ics }' "$1"
}

peak_tree_rss_kb() {
  [[ -s "$1" ]] || { echo ""; return; }
  awk -F, 'NR > 1 && $9 ~ /python/ { s[$1] += $4 } END { m = 0; for (k in s) if (s[k] > m) m = s[k]; printf "%d\n", m / 1024 }' "$1"
}

append_row() { # experiment kind impl dataset vocab w c rep status rc timefields peak started dir
  local bytes; bytes=$(file_bytes "${DATA[$4]:-}")
  echo "$RUN_ID,$1,$2,$3,$4,$bytes,$5,$6,$7,$8,$9,${10},${11},${12},${13},${14}" >> "$RUNS_CSV"
}

declare -A GAVE_UP=()   # "exp:impl" -> 1 once an impl timed out in "scale"
LAST_STATUS=""

# run_case EXPERIMENT KIND IMPL DATASET VOCAB WORKERS CHUNKS REP
#   KIND: time | pyspy_<format> | memray
run_case() {
  local exp=$1 kind=$2 impl=$3 ds=$4 vocab=$5 w=$6 c=$7 rep=$8
  local path="${DATA[$ds]:-}"
  local name="${ds}_v${vocab}_w${w}_c${c}_r${rep}"
  local dir="$OUT/$exp/$kind/$impl/$name"
  local variant="$OUT/variants/run_bpe_${impl}.py"
  PLANNED=$((PLANNED + 1))
  LAST_STATUS=""

  if [[ -f "$dir/status" ]] && grep -qE '^(ok|timeout)$' "$dir/status"; then
    LAST_STATUS=$(<"$dir/status"); log "skip (already $LAST_STATUS): $exp/$kind/$impl/$name"; return
  fi
  if [[ -z "$path" || ! -f "$path" ]]; then
    LAST_STATUS=skipped; ((DRY_RUN)) && return
    mkdir -p "$dir"; echo skipped > "$dir/status"
    append_row "$exp" "$kind" "$impl" "$ds" "$vocab" "$w" "$c" "$rep" skipped "" ",,,,,,,," "" "" "$dir"
    log "skip (missing data): $exp/$kind/$impl/$name"; return
  fi

  local base=("$PY" "$variant" "$path" -v "$vocab" -s "$SPECIAL_TOKEN" -w "$w" -c "$c")
  local cmd=()
  case "$kind" in
    time) cmd=("${base[@]}") ;;
    pyspy_*)
      local fmt=${kind#pyspy_} ext extra=()
      case "$fmt" in
        raw) ext=raw.txt ;;
        speedscope) ext=speedscope.json ;;
        chrometrace) ext=chrome.json; extra=(--idle) ;;   # idle shows main waiting on workers
        flamegraph) ext=svg ;;
        *) die "unknown py-spy format $fmt" ;;
      esac
      local pyspy_cmd; read -ra pyspy_cmd <<< "$PYSPY"
      cmd=("${pyspy_cmd[@]}" record --format "$fmt" --subprocesses --rate "$PYSPY_RATE"
           ${extra[@]+"${extra[@]}"} -o "$dir/profile.$ext" -- "${base[@]}") ;;
    memray)
      cmd=("$PY" -m memray run --follow-fork -f -o "$dir/mem.bin" "${base[@]:1}") ;;
    *) die "unknown kind $kind" ;;
  esac

  local full=(/usr/bin/time -v -o "$dir/time.txt")
  ((TIMEOUT > 0)) && full+=(timeout -s INT -k 60 "$TIMEOUT")
  full+=("${cmd[@]}")

  if ((DRY_RUN)); then printf '%q ' "${full[@]}"; echo; return; fi

  rm -rf "$dir"; mkdir -p "$dir"
  printf '%q ' "${cmd[@]}" > "$dir/cmd.txt"; echo >> "$dir/cmd.txt"
  local started; started=$(date -Iseconds)
  log "run  $exp/$kind/$impl/$name"

  local size; size=$(file_bytes "$path")
  if [[ -n "$size" ]] && ((size <= WARM_MAX_BYTES)); then cat "$path" > /dev/null; fi

  "${full[@]}" > "$dir/stdout.log" 2> "$dir/stderr.log" &
  CUR_PID=$!
  local spid=""
  if [[ "$kind" == time ]] && ((SAMPLE)); then
    "$PY" "$OUT/tools/sampler.py" "$CUR_PID" "$dir/timeline.csv" "$SAMPLE_INTERVAL" 2>> "$dir/stderr.log" &
    spid=$!
  fi
  wait "$CUR_PID"; local rc=$?
  CUR_PID=""
  [[ -n "$spid" ]] && wait "$spid" 2>/dev/null

  local status=ok
  if ((rc == 124 || rc == 137)) && ((TIMEOUT > 0)); then status=timeout
  elif ((rc != 0)); then status=failed; fi

  if [[ "$kind" == memray ]]; then
    local b
    for b in "$dir"/mem.bin "$dir"/mem.bin.*; do
      [[ -f "$b" ]] || continue
      "$PY" -m memray stats --json -f -o "$b.stats.json" "$b" > /dev/null 2>> "$dir/reports.log" || true
      "$PY" -m memray summary "$b" > "$b.summary.txt" 2>> "$dir/reports.log" || true
      "$PY" -m memray flamegraph --temporal -f -o "$b.temporal.html" "$b" > /dev/null 2>> "$dir/reports.log" || true
      "$PY" "$OUT/tools/memray_snapshots.py" "$b" "$b.snapshots.csv" 2>> "$dir/reports.log" || true
    done
  fi

  echo "$status" > "$dir/status"
  append_row "$exp" "$kind" "$impl" "$ds" "$vocab" "$w" "$c" "$rep" "$status" "$rc" \
    "$(parse_time "$dir/time.txt")" "$(peak_tree_rss_kb "$dir/timeline.csv")" "$started" "$dir"
  log "     -> $status (exit $rc, $(awk -F, '{print $1"s"}' <<< "$(parse_time "$dir/time.txt")"))"
  [[ "$status" == failed ]] && log "     see $dir/stderr.log"
  LAST_STATUS=$status
}

# ------------------------------- experiments ----------------------------------

exp_sysinfo() {
  ((DRY_RUN)) && return
  log "== sysinfo"
  local s="$OUT/system"
  {
    echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
    echo; nproc --all; echo; lscpu 2>/dev/null; echo; free -b 2>/dev/null
  } > "$s/machine.txt"
  {
    "$PY" --version; "$PY" -c "import sys; print(sys.executable)"
    "$PY" -c "import multiprocessing as m; print('mp start method:', m.get_start_method())"
    "$PY" -m memray --version 2>/dev/null | sed 's/^/memray /'
    read -ra _p <<< "$PYSPY"; "${_p[-1]}" --version 2>/dev/null
    /usr/bin/time --version 2>&1 | head -1
  } > "$s/versions.txt" 2>&1
  (uv pip freeze --python "$PY" 2>/dev/null || "$PY" -m pip freeze 2>/dev/null) > "$s/packages.txt"
  { git rev-parse HEAD; git status --short; } > "$s/git.txt" 2>&1
  git diff > "$s/git.diff" 2>/dev/null
  {
    echo "key,path,bytes,real_vocab"
    local k; for k in "${!DATA[@]}"; do echo "$k,${DATA[$k]},$(file_bytes "${DATA[$k]}"),${REAL_VOCAB[$k]}"; done
  } > "$s/datasets.csv"
  local k; for k in "${!DATA[@]}"; do
    [[ -f "${DATA[$k]}" ]] && "$PY" "$RUN_BPE" "${DATA[$k]}" --estimate > "$s/estimate_$k.txt" 2>&1
  done
  {
    echo "RUN_ID=$RUN_ID"; echo "EXPERIMENTS=${EXPERIMENTS[*]}"
    declare -p PY RUN_BPE IMPL_PACKAGE IMPLS PARALLEL_IMPLS DATA REAL_VOCAB W C REPEATS \
      BASELINE_DATASETS PROFILE_DATASET PYSPY PYSPY_RATE PYSPY_FORMATS VOCAB_DATASET VOCAB_SWEEP \
      SWEEP_DATASET WORKER_SWEEP WORKER_SWEEP_CHUNKS CHUNK_SWEEP CHUNK_SWEEP_WORKERS SWEEP_VOCAB \
      SCALE_DATASETS SCALE_VOCAB SCALE_REPEATS VERIFY_DATASET VERIFY_VOCAB TIMEOUT SAMPLE \
      SAMPLE_INTERVAL WARM_MAX_BYTES
  } > "$OUT/config.txt"
}

exp_verify() {
  log "== verify: same merges from every impl? ($VERIFY_DATASET, vocab $VERIFY_VOCAB)"
  local dir="$OUT/verify" impl path="${DATA[$VERIFY_DATASET]}"
  for impl in "${IMPLS[@]}"; do
    PLANNED=$((PLANNED + 1))
    local cmd=("$PY" "$OUT/tools/verify.py" run "$IMPL_PACKAGE.$impl" "$path" "$VERIFY_VOCAB" "$W" "$C" "$SPECIAL_TOKEN" "$dir/$impl")
    if ((DRY_RUN)); then printf '%q ' "${cmd[@]}"; echo; continue; fi
    [[ -f "$dir/$impl.json" ]] && { log "skip (done): verify/$impl"; continue; }
    mkdir -p "$dir"
    log "run  verify/$impl"
    "${cmd[@]}" > "$dir/$impl.stdout.log" 2> "$dir/$impl.stderr.log" || log "     -> failed, see $dir/$impl.stderr.log"
  done
  ((DRY_RUN)) || "$PY" "$OUT/tools/verify.py" compare "$dir" 2>&1 | tee "$dir/summary.txt" | tee -a "$LOG"
}

exp_baseline() {
  log "== baseline: every impl on ${BASELINE_DATASETS[*]}, $REPEATS repeats"
  local ds rep impl
  for ds in "${BASELINE_DATASETS[@]}"; do
    for rep in $(seq 1 "$REPEATS"); do
      for impl in "${IMPLS[@]}"; do   # interleave impls so drift hits all of them equally
        run_case baseline time "$impl" "$ds" "${REAL_VOCAB[$ds]}" "$W" "$C" "$rep"
      done
    done
  done
}

exp_profile() {
  log "== profile: py-spy (${PYSPY_FORMATS[*]}) on $PROFILE_DATASET"
  local impl fmt
  for impl in "${IMPLS[@]}"; do
    for fmt in "${PYSPY_FORMATS[@]}"; do
      run_case profile "pyspy_$fmt" "$impl" "$PROFILE_DATASET" "${REAL_VOCAB[$PROFILE_DATASET]}" "$W" "$C" 1
    done
  done
}

exp_memray() {
  log "== memray on $PROFILE_DATASET"
  local impl
  for impl in "${IMPLS[@]}"; do
    run_case memray memray "$impl" "$PROFILE_DATASET" "${REAL_VOCAB[$PROFILE_DATASET]}" "$W" "$C" 1
  done
}

exp_vocab() {
  log "== vocab sweep on $VOCAB_DATASET: ${VOCAB_SWEEP[*]}"
  local rep v impl
  for rep in $(seq 1 "$REPEATS"); do
    for v in "${VOCAB_SWEEP[@]}"; do
      for impl in "${IMPLS[@]}"; do
        run_case vocab time "$impl" "$VOCAB_DATASET" "$v" "$W" "$C" "$rep"
      done
    done
  done
}

sweep_vocab() { echo "${SWEEP_VOCAB:-${REAL_VOCAB[$SWEEP_DATASET]}}"; }

exp_workers() {
  ((${#PARALLEL_IMPLS[@]})) || { log "== workers: no PARALLEL_IMPLS, skipping"; return; }
  log "== workers sweep on $SWEEP_DATASET: -w ${WORKER_SWEEP[*]} with -c $WORKER_SWEEP_CHUNKS"
  local rep w impl cores; cores=$(nproc --all)
  for rep in $(seq 1 "$REPEATS"); do
    for w in "${WORKER_SWEEP[@]}"; do
      ((w > WORKER_SWEEP_CHUNKS)) && continue
      ((w > cores)) && log "note: -w $w is more than the $cores logical cores"
      for impl in "${PARALLEL_IMPLS[@]}"; do
        run_case workers time "$impl" "$SWEEP_DATASET" "$(sweep_vocab)" "$w" "$WORKER_SWEEP_CHUNKS" "$rep"
      done
    done
  done
}

exp_chunks() {
  ((${#PARALLEL_IMPLS[@]})) || { log "== chunks: no PARALLEL_IMPLS, skipping"; return; }
  log "== chunks sweep on $SWEEP_DATASET: -c ${CHUNK_SWEEP[*]} with -w $CHUNK_SWEEP_WORKERS"
  local rep c impl
  for rep in $(seq 1 "$REPEATS"); do
    for c in "${CHUNK_SWEEP[@]}"; do
      ((CHUNK_SWEEP_WORKERS > c)) && continue
      for impl in "${PARALLEL_IMPLS[@]}"; do
        run_case chunks time "$impl" "$SWEEP_DATASET" "$(sweep_vocab)" "$CHUNK_SWEEP_WORKERS" "$c" "$rep"
      done
    done
  done
}

exp_scale() {
  log "== scale: ${SCALE_DATASETS[*]} at vocab $SCALE_VOCAB, timeout ${TIMEOUT}s per run"
  local impl ds rep
  for impl in "${IMPLS[@]}"; do
    for ds in "${SCALE_DATASETS[@]}"; do
      for rep in $(seq 1 "$SCALE_REPEATS"); do
        if [[ -n "${GAVE_UP[scale:$impl]:-}" ]]; then
          PLANNED=$((PLANNED + 1))
          ((DRY_RUN)) && continue
          local d="$OUT/scale/time/$impl/${ds}_v${SCALE_VOCAB}_w${W}_c${C}_r${rep}"
          [[ -f "$d/status" ]] && continue
          mkdir -p "$d"; echo skipped > "$d/status"
          append_row scale time "$impl" "$ds" "$SCALE_VOCAB" "$W" "$C" "$rep" skipped "" ",,,,,,,," "" "" "$d"
          log "skip (timed out on a smaller file): scale/$impl/$ds"
          continue
        fi
        run_case scale time "$impl" "$ds" "$SCALE_VOCAB" "$W" "$C" "$rep"
        [[ "$LAST_STATUS" == timeout ]] && GAVE_UP[scale:$impl]=1
      done
    done
  done
}

# ---------------------------------- main --------------------------------------

write_tools
preflight
log "Run $RUN_ID -> $OUT"
log "Implementations: ${IMPLS[*]} (parallel: ${PARALLEL_IMPLS[*]:-none})"
log "Experiments: ${EXPERIMENTS[*]}"
((DRY_RUN)) && log "Dry run: printing commands only"

for e in "${EXPERIMENTS[@]}"; do "exp_$e"; done

if ((DRY_RUN)); then
  log "Dry run done: $PLANNED runs planned. Nothing was executed."
  rm -rf "$OUT"
else
  log "All done. $(($(wc -l < "$RUNS_CSV") - 1)) rows in $RUNS_CSV"
  log "Status counts: $(awk -F, 'NR > 1 { c[$11]++ } END { for (k in c) printf "%s=%d ", k, c[k] }' "$RUNS_CSV")"
fi
