# run_bpe: running and profiling

Quick reference for training BPE with `scripts/run_bpe.py` and profiling it.

All commands are run from the repo root. They call the virtual environment's
Python directly (`.venv/bin/python`) rather than `uv run`, so that the profilers
measure Python and not the `uv` launcher.

Examples use the small TinyStories validation file and the handout's vocab size.
Substitute your own file, vocab size, workers and chunks. Keep `-w` and `-c` the
same across experiments so results stay comparable.

> `data/` is a symlink to the dataset directory on `/mnt`
> (`ln -s /mnt/path/to/data data`). Check it with `ls -l data`.

---

## 1. Running run_bpe

### Arguments

| Flag | Meaning |
|---|---|
| `filepath` (positional) | Input corpus |
| `--estimate`, `-e` | Only print recommended workers/chunks, no training |
| `--vocab-size`, `-v` | Target vocab size (> 256), required for training |
| `--special-tokens`, `-s` | Special tokens (default `<\|endoftext\|>`) |
| `--num-workers`, `-w` | Parallel pretokenization workers, required for training |
| `--num-chunks`, `-c` | Number of chunks (must be ≥ workers), required for training |

### Step 1: estimate workers and chunks

```
.venv/bin/python scripts/run_bpe.py data/TinyStoriesV2-GPT4-valid.txt --estimate
```

### Step 2: train

```
.venv/bin/python scripts/run_bpe.py data/TinyStoriesV2-GPT4-valid.txt -v 10000 -w 4 -c 8
```

### Optional: whole-run totals

```
/usr/bin/time -v .venv/bin/python scripts/run_bpe.py data/TinyStoriesV2-GPT4-valid.txt -v 10000 -w 4 -c 8
```

Use the full path `/usr/bin/time`, because the shell's built-in `time` has no
`-v`. Look at:

- **Elapsed (wall clock) time**
- **Percent of CPU this job got**: above 100% means several cores were used
- **Maximum resident set size**: peak memory as tracked by the OS, in KiB

---

## 2. Profiling time with py-spy + speedscope

### Record

```
py-spy record --format speedscope --subprocesses -o profile.speedscope.json -- .venv/bin/python scripts/run_bpe.py data/TinyStoriesV2-GPT4-valid.txt -v 10000 -w 4 -c 8
```

| Option | Why |
|---|---|
| `--format speedscope` | JSON for the speedscope viewer (keeps time order) |
| `--subprocesses` | Also sample the pretokenization workers |
| `--idle` (optional) | Keep samples where a thread is waiting. Shows the main process blocked on workers |
| `--rate N` (optional) | Samples per second. Higher means more detail, more overhead |
| `--function` (optional) | Group by function instead of by line |
| `--` | Separates py-spy's options from the command to run |

Other formats: `flamegraph` (SVG), `chrometrace` (timeline view in Perfetto),
`raw` (text "collapsed stacks" for your own analysis: `a;b;c <sample count>`).

If py-spy reports a permission error when following subprocesses, see "ptrace"
in the py-spy README.

### View

Open `profile.speedscope.json` in speedscope (speedscope.app, or a local
install).

- **Each process/thread is a separate profile.** Switch between them with the
  selector at the top centre. Pretokenization work is in the **worker**
  profiles. In the main process it looks like waiting, which is hidden unless
  you record with `--idle`.
- **Time Order**: what happened when.
- **Left Heavy**: identical call paths merged and sorted by total time. Use this
  to answer "what's expensive?"
- **Sandwich**: per-function table with self time vs total time.

### Things to check

- Do all workers take about the same time? If not, chunks may be uneven.
- Inside a worker: is the time in regex matching, counting, or reading/decoding?
- Time spent sending results back between processes (pickle) at the end of
  pretokenization.
- The merge phase in the main process.

---

## 3. Profiling memory with memray

### Install (once)

```
uv add --dev memray
```

memray has to be installed in the project's venv so the script's imports work.

### Record

```
.venv/bin/python -m memray run --follow-fork -o bpe_mem.bin scripts/run_bpe.py data/TinyStoriesV2-GPT4-valid.txt -v 10000 -w 4 -c 8
```

- Add `-f` to overwrite an existing capture file.
- `--follow-fork` tracks worker processes, but **only if they are started with
  `fork`**. That's the Linux default up to Python 3.13 (3.14 switched to
  `forkserver`). If your code picks a start method explicitly (`get_context` or
  `set_start_method`), that choice applies instead.
- Each worker writes **its own** capture file, `bpe_mem.bin.<pid>`.
  `bpe_mem.bin` is the **main process only**.
- `--native` (optional) also tracks allocations made inside C extensions. It's
  slower, so start without it.

### Reports

Quick text overview:

```
.venv/bin/python -m memray summary bpe_mem.bin
```

Flame graph with a memory-over-time chart (writes an HTML file, memray prints
the name):

```
.venv/bin/python -m memray flamegraph --temporal bpe_mem.bin
```

Run the same commands on a `bpe_mem.bin.<pid>` file to see a worker. memray
does not merge processes into one report.

In the flame graph, bar width = memory **held at the peak** (not time). In the
temporal chart, select a time range to see what was allocated in it.

### Things to check

- **Main process:** when does its peak happen (pretokenization, combining
  worker results, or merging)? What owns the memory at that point? Does memory
  drop before merging starts?
- **Workers:** what's each worker's peak, and what holds it?
- **Sanity check with an estimate:** unique pretokens × bytes per entry
  (check with `sys.getsizeof`) vs what memray reports.
- **Compare with `/usr/bin/time -v`:** RSS is usually higher than memray's
  numbers. memray counts what Python *allocated*. RSS counts what the OS gave
  the process, including the interpreter, libraries, and memory Python freed
  but kept for reuse.

---

## Housekeeping

Keep profiling output out of git: `*.speedscope.json`, `*.bin`, `*.bin.*`,
`memray-*.html`, `profile.raw.txt`.
