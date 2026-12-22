#!/usr/bin/env bash
# =============================================================================
# bpe_experiments.sh: run the BPE timing/profiling experiments, keep raw output
# =============================================================================
#
# Run from the repo root (for long runs, inside tmux so it survives logout):
#
#   bash scripts/bpe_experiments.sh --dry-run           # print every command, run nothing
#   bash scripts/bpe_experiments.sh                     # all experiments, in order
#   bash scripts/bpe_experiments.sh verify baseline     # only some experiments
#   bash scripts/watch_experiments.sh                   # (other terminal) follow problems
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
# Memory safety (the machine must never run out of memory):
#   * Before a run: its peak memory is estimated (for scale, from the measured
#     peak at the previous size). The run is skipped if the estimate exceeds
#     MemAvailable - MEM_RESERVE_GB.
#   * During a run: it runs in its own session, under a watchdog that polls
#     every WATCH_INTERVAL s and kills the whole process tree if MemAvailable
#     drops below MIN_AVAIL_GB or swap use grows by MAX_SWAP_GROWTH_GB.
#     The watchdog also enforces TIMEOUT.
#   * Runs get oom_score_adj=1000: if memory ever runs out anyway, the kernel
#     kills the experiment first, not sshd or anything else.
#   * In scale, an impl that is killed (memory or timeout) at one size is not
#     run at larger sizes.
#
# Each run gets its own folder under $OUT (default results/bpe_experiments):
#   cmd.txt  stdout.log  stderr.log  time.txt (/usr/bin/time -v)
#   guard.txt (elapsed_s, peak_tree_rss_kb = peak RSS summed over all processes,
#              min_mem_available_kb, killed = reason if the watchdog killed it)
#   status (ok | failed | timeout | memguard)  exit_code
#   + profile.speedscope.json (py-spy) or mem.bin* and reports (memray)
# Runs with --verbose print one line per merge, prefixed with seconds since
# training started, so stdout.log also gives pretokenisation time and per-merge cost.
#
# Rerunning resumes: runs with status ok, timeout or memguard are skipped
# (failed runs are retried). Delete a run's folder to redo it. Nothing is
# parsed here: analyse the run folders afterwards in Python.
#
# Settings can be overridden from the environment, e.g. TIMEOUT=3600 W=8 bash ...
# =============================================================================

set -uo pipefail

# ---------------------------------- config -----------------------------------

PY="${PY:-.venv/bin/python}"
PYSPY="${PYSPY:-py-spy}"
RUN_BPE="scripts/run_bpe.py"
OUT="${OUT:-results/bpe_experiments}"
TIMEOUT="${TIMEOUT:-14400}"                    # seconds per run (4 h); 0 = no limit
W="${W:-16}"                                   # workers for parallel impls (and min chunks)

MEM_RESERVE_GB="${MEM_RESERVE_GB:-20}"         # a run starts only if its estimate fits in MemAvailable minus this
MIN_AVAIL_GB="${MIN_AVAIL_GB:-10}"             # watchdog kills a run when MemAvailable falls below this
MAX_SWAP_GROWTH_GB="${MAX_SWAP_GROWTH_GB:-4}"  # ... or when swap use grows by more than this
WATCH_INTERVAL="${WATCH_INTERVAL:-0.5}"        # seconds between watchdog checks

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

# Peak-memory estimates used before a run has been measured:
#   serial impls: bytes of memory per corpus byte (measured 65 and 25 on TS-valid;
#                 OWT needs more, its text is stored at 4 bytes per character)
#   parallel impls: per worker, WORKER_MEM_FACTOR x chunk size (bytes + decoded
#                 text + split copy + counter)
MEM_PER_BYTE_minbpe=70
MEM_PER_BYTE_frequencybpe=30
WORKER_MEM_FACTOR=9

# Which runs the scale experiment does: full | partial | skip
scale_mode() { # impl size
  case "$1:$2" in
    minbpe:2M|minbpe:8M|minbpe:32M)    echo full ;;
    minbpe:128M|minbpe:512M)           echo partial ;;
    minbpe:*)                          echo skip ;;
    frequencybpe:2G)                   echo partial ;;
    frequencybpe:8G|frequencybpe:full) echo skip ;;
    *)                                 echo full ;;
  esac
}

# --------------------------------- helpers -----------------------------------

DRY_RUN=0
EXPERIMENTS=()
CUR_PID=""          # session leader of the run in progress
CUR_SID=""          # its session id, once verified (== CUR_PID)
CUR_WATCHDOG=""
LAST_STATUS=""
LAST_PEAK_KB=0

log() {
  local line; printf -v line '[%(%Y-%m-%d %H:%M:%S)T] %s' -1 "$*"
  if ((DRY_RUN)); then echo "$line"; else echo "$line" | tee -a "$OUT/experiments.log"; fi
}

die() { log "ERROR: $*"; stop_current; exit 1; }

corpus() { [[ "$1" == full ]] && echo "$OWT_TRAIN" || echo "$PREFIX_DIR/owt_$1.txt"; }
file_bytes() { stat -c %s "$1" 2>/dev/null || echo 0; }
is_serial() { [[ "$1" == minbpe || "$1" == frequencybpe ]]; }
gib() { awk -v k="${1:-0}" 'BEGIN { printf "%.1f GiB", k / 1024^2 }'; }   # kB -> "x.y GiB"
guard_value() { awk -v k="$2" 'index($0, k "=") == 1 { print substr($0, length(k) + 2) }' "$1" 2>/dev/null; }

# "MemAvailable_kB SwapUsed_kB"
meminfo_kb() {
  awk '/^MemAvailable:/ { a = $2 } /^SwapTotal:/ { t = $2 } /^SwapFree:/ { f = $2 }
       END { print a + 0, t - f }' /proc/meminfo
}
mem_budget_kb() { local a s; read -r a s < <(meminfo_kb); echo $((a - MEM_RESERVE_GB * 1024 * 1024)); }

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

# Static peak-memory estimate in kB.
mem_needed_kb() { # impl bytes w c
  local per="MEM_PER_BYTE_$1"
  if [[ -n "${!per:-}" ]]; then echo $(( ${!per} * $2 / 1024 ))
  else echo $(( $3 * WORKER_MEM_FACTOR * (($2 + $4 - 1) / $4) / 1024 )); fi
}

# ---------------------- running one command safely ---------------------------

# True while any non-zombie process is left in session SID.
session_alive() { ps -o stat= -s "$1" 2>/dev/null | awk '$1 !~ /^Z/ { f = 1 } END { exit !f }'; }

wait_session_gone() { # SID SECONDS
  local i
  for ((i = 0; i < $2 * 2; i++)); do session_alive "$1" || return 0; sleep 0.5; done
  return 1
}

# Signal every process in session SID. With KILL, the leader (/usr/bin/time)
# goes last, so it can still write time.txt.
kill_session() { # SIGNAL SID
  local sig=$1 sid=$2 p i
  [[ -n "$sid" && "$sid" -gt 1 ]] || return 0
  for p in $(pgrep -s "$sid"); do
    [[ "$p" == "$sid" ]] || kill -s "$sig" "$p" 2>/dev/null
  done
  [[ "$sig" == KILL ]] || return 0
  for ((i = 0; i < 10; i++)); do session_alive "$sid" || return 0; sleep 0.5; done
  for p in $(pgrep -s "$sid"); do kill -s KILL "$p" 2>/dev/null; done
}

# Polls until process PID exits; kills its session on low memory or timeout.
# Writes GUARD_FILE when done.
watchdog() { # PID GUARD_FILE LIMIT_S
  local pid=$1 gfile=$2 limit=$3
  local t0=$EPOCHSECONDS avail swap swap0 rss peak=0 minavail=-1 killed=""
  local min_kb=$((MIN_AVAIL_GB * 1024 * 1024)) swap_kb=$((MAX_SWAP_GROWTH_GB * 1024 * 1024))
  read -r avail swap0 < <(meminfo_kb)
  swap=$swap0
  while kill -0 "$pid" 2>/dev/null; do
    read -r avail swap < <(meminfo_kb)
    rss=$(ps -o rss= -s "$pid" 2>/dev/null | awk '{ s += $1 } END { print s + 0 }')
    ((rss > peak)) && peak=$rss
    ((minavail < 0 || avail < minavail)) && minavail=$avail
    if ((avail < min_kb)); then killed="memguard: MemAvailable fell to $((avail / 1024)) MiB"; break; fi
    if ((swap - swap0 > swap_kb)); then killed="memguard: swap use grew by $(((swap - swap0) / 1024)) MiB"; break; fi
    if ((limit > 0 && EPOCHSECONDS - t0 > limit)); then killed="timeout"; break; fi
    sleep "$WATCH_INTERVAL"
  done
  if [[ "$killed" == timeout ]]; then
    kill_session INT "$pid"                  # lets py-spy write its profile
    wait_session_gone "$pid" 60 || kill_session KILL "$pid"
  elif [[ -n "$killed" ]]; then
    kill_session KILL "$pid"
  fi
  printf 'killed=%s\nelapsed_s=%s\npeak_tree_rss_kb=%s\nmin_mem_available_kb=%s\nswap_growth_kb=%s\n' \
    "$killed" "$((EPOCHSECONDS - t0))" "$peak" "$minavail" "$((swap - swap0))" > "$gfile"
}

# guarded GUARD_FILE LIMIT_S STDOUT STDERR CMD...
# Runs CMD in a new session (so the whole tree can be killed), with
# oom_score_adj=1000 and default SIGINT handling, under the watchdog.
# Sets GUARD_RC and GUARD_STATUS (ok | failed | timeout | memguard).
guarded() {
  local gfile=$1 limit=$2 sout=$3 serr=$4; shift 4
  "$PY" -c '
import os, signal, sys
os.setsid()  # fails (no fork) if already a group leader, so the session is always ours
with open("/proc/self/oom_score_adj", "w") as f:
    f.write("1000")
signal.signal(signal.SIGINT, signal.SIG_DFL)   # bash ignores INT in background jobs
signal.signal(signal.SIGQUIT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])
' "$@" > "$sout" 2> "$serr" &
  CUR_PID=$!
  local i sid=""
  for ((i = 0; i < 100; i++)); do
    sid=$(ps -o sid= -p "$CUR_PID" 2>/dev/null | tr -d ' ')
    [[ -z "$sid" || "$sid" == "$CUR_PID" ]] && break
    sleep 0.05
  done
  if [[ -n "$sid" && "$sid" != "$CUR_PID" ]]; then
    local bad=$CUR_PID
    kill -KILL "$bad" 2>/dev/null; wait "$bad" 2>/dev/null; CUR_PID=""
    die "a run did not get its own session (pid $bad, sid $sid); stopping to be safe"
  fi
  CUR_SID=$CUR_PID
  watchdog "$CUR_PID" "$gfile" "$limit" &
  CUR_WATCHDOG=$!
  wait "$CUR_PID"; GUARD_RC=$?
  wait "$CUR_WATCHDOG" 2>/dev/null
  CUR_PID=""; CUR_SID=""; CUR_WATCHDOG=""
  case "$(guard_value "$gfile" killed)" in
    memguard*) GUARD_STATUS=memguard ;;
    timeout)   GUARD_STATUS=timeout ;;
    *)         if ((GUARD_RC == 0)); then GUARD_STATUS=ok; else GUARD_STATUS=failed; fi ;;
  esac
}

# Stop the run in progress (on Ctrl-C, kill, or error).
stop_current() {
  [[ -n "$CUR_WATCHDOG" ]] && kill "$CUR_WATCHDOG" 2>/dev/null
  if [[ -n "$CUR_SID" ]]; then
    kill_session INT "$CUR_SID"
    wait_session_gone "$CUR_SID" 30 || kill_session KILL "$CUR_SID"
  elif [[ -n "$CUR_PID" ]]; then
    kill -KILL "$CUR_PID" 2>/dev/null
  fi
  CUR_PID=""; CUR_SID=""; CUR_WATCHDOG=""
}

on_signal() {
  trap - INT TERM HUP
  log "Interrupted: stopping the current run. Rerun the same command to resume."
  stop_current
  exit 130
}

# run NAME WRAP ARGS...   WRAP: plain | pyspy | memray; ARGS go to run_bpe.py
# Sets LAST_STATUS and LAST_PEAK_KB.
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
  LAST_STATUS=""; LAST_PEAK_KB=0

  if ((DRY_RUN)); then echo "  $name: $(printf '%q ' "${cmd[@]}")"; return 0; fi
  local prev; prev=$(cat "$dir/status" 2>/dev/null)
  case "$prev" in
    ok|timeout|memguard)
      LAST_STATUS=$prev; LAST_PEAK_KB=$(guard_value "$dir/guard.txt" peak_tree_rss_kb)
      log "skip (already $prev)  $name"; return 0 ;;
  esac

  rm -rf "$dir"; mkdir -p "$dir"
  printf '%q ' "${cmd[@]}" > "$dir/cmd.txt"; echo >> "$dir/cmd.txt"
  log "run          $name"
  guarded "$dir/guard.txt" "$TIMEOUT" "$dir/stdout.log" "$dir/stderr.log" \
    /usr/bin/time -v -o "$dir/time.txt" "${cmd[@]}"
  echo "$GUARD_STATUS" > "$dir/status"
  echo "$GUARD_RC" > "$dir/exit_code"
  LAST_STATUS=$GUARD_STATUS
  LAST_PEAK_KB=$(guard_value "$dir/guard.txt" peak_tree_rss_kb)

  local wall summary
  wall=$(awk -F': ' '/Elapsed \(wall clock\)/ { print $NF }' "$dir/time.txt" 2>/dev/null)
  summary="wall ${wall:-?s}, peak memory $(gib "$LAST_PEAK_KB") (all processes), lowest MemAvailable $(gib "$(guard_value "$dir/guard.txt" min_mem_available_kb)")"
  case "$GUARD_STATUS" in
    ok)       log "  -> ok: $summary" ;;
    failed)   log "  -> FAILED (exit $GUARD_RC): $summary; see $dir/stderr.log" ;;
    timeout)  log "  -> TIMEOUT after ${TIMEOUT}s: $summary" ;;
    memguard) log "  -> MEMGUARD killed it ($(guard_value "$dir/guard.txt" killed)): $summary" ;;
  esac
}

# bpe NAME WRAP IMPL FILE VOCAB W C [EXTRA...]: checks the file and the
# static memory estimate, then runs.
bpe() {
  local name=$1 wrap=$2 impl=$3 file=$4 vocab=$5 w=$6 c=$7; shift 7
  if ((!DRY_RUN)); then
    LAST_STATUS=skipped; LAST_PEAK_KB=0
    if [[ ! -f "$file" ]]; then log "SKIP (no file $file)  $name"; return; fi
    local need budget
    need=$(mem_needed_kb "$impl" "$(file_bytes "$file")" "$w" "$c")
    budget=$(mem_budget_kb)
    if ((need > budget)); then
      log "SKIP (estimated $(gib "$need") > budget $(gib "$budget"))  $name"; return
    fi
  fi
  run "$name" "$wrap" "$file" -i "$impl" -v "$vocab" -w "$w" -c "$c" "$@"
}

preflight() {
  [[ -x "$PY" ]] || { echo "Python not found at $PY (run from the repo root)" >&2; exit 1; }
  [[ -x /usr/bin/time ]] || { echo "/usr/bin/time missing (install 'time')" >&2; exit 1; }
  local t; for t in pgrep ps awk setsid; do
    command -v "$t" > /dev/null || { echo "$t missing" >&2; exit 1; }
  done
  ((BASH_VERSINFO[0] >= 5)) || { echo "needs bash 5 (EPOCHSECONDS)" >&2; exit 1; }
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
    echo; echo "TIMEOUT=$TIMEOUT W=$W MEM_RESERVE_GB=$MEM_RESERVE_GB MIN_AVAIL_GB=$MIN_AVAIL_GB"
    echo "MAX_SWAP_GROWTH_GB=$MAX_SWAP_GROWTH_GB WATCH_INTERVAL=$WATCH_INTERVAL PYSPY=$PYSPY"
  } > "$OUT/system/$(date +%Y%m%d-%H%M%S).txt" 2>&1
}

# ------------------------------- experiments ---------------------------------

exp_prep() {
  log "== prep: OWT prefixes ${PREFIX_SIZES[*]} -> $PREFIX_DIR"
  local cmd=("$PY" scripts/make_owt_prefixes.py "$OWT_TRAIN" "$PREFIX_DIR" "${PREFIX_SIZES[@]}")
  if ((DRY_RUN)); then echo "  $(printf '%q ' "${cmd[@]}")"; return; fi
  mkdir -p "$OUT/prep"
  guarded "$OUT/prep/guard.txt" 0 "$OUT/prep/stdout.log" "$OUT/prep/stderr.log" "${cmd[@]}"
  cat "$OUT/prep/stdout.log" "$OUT/prep/stderr.log" | tee -a "$OUT/experiments.log"
  [[ "$GUARD_STATUS" == ok ]] || die "prep failed ($GUARD_STATUS), see $OUT/prep/"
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
  "$PY" - "$OUT/verify" "${IMPLS[@]}" <<'EOF' 2>&1 | tee "$OUT/verify/summary.txt" | tee -a "$OUT/experiments.log"
import pickle, sys
from pathlib import Path
out, impls = Path(sys.argv[1]), sys.argv[2:]
ref_impl = impls[-1]
load = lambda i: pickle.load(open(out / i / "merges.pkl", "rb"))
ref = load(ref_impl)
print(f"reference: {ref_impl}")
for impl in impls:
    if not (out / impl / "merges.pkl").exists():
        print(f"{impl:16s} missing (VERIFY FAILED)"); continue
    r = load(impl)
    m, rm = r["merges"], ref["merges"]
    diff = next((i for i, (a, b) in enumerate(zip(m, rm)) if a != b), None)
    if diff is None and len(m) != len(rm):
        diff = min(len(m), len(rm))
    same = diff is None and r["vocab"] == ref["vocab"]
    print(f"{impl:16s} merges={len(m):5d} same_merges={diff is None!s:5s} "
          f"same_vocab={r['vocab'] == ref['vocab']!s:5s} first_diff={diff}"
          + ("" if same else "  (VERIFY FAILED)"))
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
  local impl file b rdir
  for impl in "${IMPLS[@]}"; do
    file=$TS_VALID
    [[ "$impl" == minbpe ]] && file=$(corpus 2M)
    bpe "profile/pyspy/$impl" pyspy "$impl" "$file" 1000 $(default_wc "$impl" "$file")
    bpe "profile/memray/$impl" memray "$impl" "$file" 1000 $(default_wc "$impl" "$file")
    ((DRY_RUN)) && continue
    # memray reports for the main process (mem.bin) and each worker (mem.bin.<pid>),
    # also under the watchdog: reading big captures can take a lot of memory.
    rdir="$OUT/profile/memray/$impl"
    for b in "$rdir"/mem.bin*; do
      [[ "$b" =~ /mem\.bin(\.[0-9]+)?$ && ! -f "$b.summary.txt" ]] || continue
      guarded "$rdir/report.guard.txt" 1800 "$b.summary.txt" "$rdir/reports.log" \
        "$PY" -m memray summary "$b"
      [[ "$GUARD_STATUS" == ok ]] || log "  memray summary $GUARD_STATUS for $b (see $rdir/reports.log)"
      guarded "$rdir/report.guard.txt" 1800 /dev/null "$rdir/reports.log" \
        "$PY" -m memray flamegraph --temporal -f -o "$b.temporal.html" "$b"
      [[ "$GUARD_STATUS" == ok ]] || log "  memray flamegraph $GUARD_STATUS for $b (see $rdir/reports.log)"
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
  local size impl mode vocab reps rep file bytes est budget size_peak
  local -A gave_up=() prev_peak=() prev_bytes=()
  for size in "${SCALE_SIZES[@]}"; do       # smallest first
    file=$(corpus "$size")
    bytes=$(file_bytes "$file")
    for impl in "${IMPLS[@]}"; do
      mode=$(scale_mode "$impl" "$size")
      case "$mode" in
        skip)    log "skip (planned, would run out of memory)  scale/$size/$impl"; continue ;;
        partial) vocab=$PARTIAL_VOCAB ;;
        full)    vocab=$SCALE_VOCAB ;;
      esac
      if [[ -n "${gave_up[$impl]:-}" ]]; then
        log "SKIP (${gave_up[$impl]}, so not larger sizes)  scale/$size/$impl"; continue
      fi
      # Serial impls: memory grows linearly with corpus size, so extrapolate
      # from the peak measured at the previous size.
      if ((!DRY_RUN)) && is_serial "$impl" && [[ -n "${prev_peak[$impl]:-}" ]] && ((bytes > 0)); then
        local pk=${prev_peak[$impl]} pb=${prev_bytes[$impl]}
        est=$(( pk * (bytes * 1000 / pb) / 1000 ))
        budget=$(mem_budget_kb)
        if ((est > budget)); then
          log "SKIP (extrapolated peak $(gib "$est") > budget $(gib "$budget"))  scale/$size/$impl"
          gave_up[$impl]="memory estimate at $size"; continue
        fi
      fi
      reps=1
      case "$size" in 2M|8M|32M|128M) [[ "$impl" != minbpe ]] && reps=3 ;; esac
      size_peak=0
      for ((rep = 1; rep <= reps; rep++)); do
        bpe "scale/$size/$impl/v$vocab/r$rep" plain "$impl" "$file" "$vocab" \
          $(default_wc "$impl" "$file") --verbose
        case "$LAST_STATUS" in
          timeout|memguard) gave_up[$impl]="$LAST_STATUS at $size"; break ;;
          ok) ((${LAST_PEAK_KB:-0} > size_peak)) && size_peak=${LAST_PEAK_KB:-0} ;;
        esac
      done
      if ((size_peak > 0)); then prev_peak[$impl]=$size_peak; prev_bytes[$impl]=$bytes; fi
    done
  done
}

# ---------------------------------- main -------------------------------------

main() {
  local ALL_EXPERIMENTS=(prep verify baseline profile workers scale) arg e
  for arg in "$@"; do
    case "$arg" in
      --dry-run|-n) DRY_RUN=1 ;;
      --help|-h) sed -n '2,/^# =====/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
      prep|verify|baseline|profile|workers|scale) EXPERIMENTS+=("$arg") ;;
      *) echo "Unknown argument: $arg (try --help)" >&2; exit 2 ;;
    esac
  done
  ((${#EXPERIMENTS[@]})) || EXPERIMENTS=("${ALL_EXPERIMENTS[@]}")

  preflight
  if ((DRY_RUN)); then
    log "Dry run: commands only (prefixes not written yet count as 0 bytes for -c)"
  else
    mkdir -p "$OUT"
    echo $$ > "$OUT/runner.pid"
    sysinfo "$@"
  fi
  trap on_signal INT TERM HUP
  log "Experiments: ${EXPERIMENTS[*]} -> $OUT"
  log "Memory guard: skip if estimate > MemAvailable - ${MEM_RESERVE_GB} GiB; kill if MemAvailable < ${MIN_AVAIL_GB} GiB or swap grows > ${MAX_SWAP_GROWTH_GB} GiB; timeout ${TIMEOUT}s"
  for e in "${EXPERIMENTS[@]}"; do "exp_$e"; done
  log "Done."
}

# Run main only when executed, so tests can source the helpers.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main "$@"; fi
