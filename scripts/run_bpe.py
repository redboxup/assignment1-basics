import sys
import math
import time
import pickle
import inspect
import psutil
import argparse
import importlib
from pathlib import Path


# Implementations selectable with --impl (modules in cs336_basics.bpe)
IMPLEMENTATIONS = ["minbpe", "frequencybpe", "parallelbpe", "incrementalbpe", "optimalbpe"]


# Resource estimation defaults
TARGET_CHUNK_SIZE_MB = 512
MEMORY_MULTIPLIER = 6
MEMORY_RESERVE_GB = 20


def positive_int(value: str) -> int:
    """Validate that an argument is a positive integer."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero"
        )
    return number


def format_bytes(size: int) -> str:
    """Convert bytes into a human-readable binary unit."""
    if size >= 1024**3:
        return f"{size / 1024**3:.2f} GiB"
    if size >= 1024**2:
        return f"{size / 1024**2:.2f} MiB"

    return f"{size / 1024:.2f} KiB"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a byte-level Byte Pair Encoding tokenizer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "filepath",
        type=Path,
        help="Path to the input corpus",
    )
    parser.add_argument(
        "--impl", "-i",
        choices=IMPLEMENTATIONS,
        default="optimalbpe",
        help="BPE implementation to train with",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every merge, each line prefixed with seconds since training started",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Save the learned vocab and merges to this pickle file",
    )
    parser.add_argument(
        "--estimate", "-e",
        action="store_true",
        help="Estimate resource requirements without running BPE training",
    )
    parser.add_argument(
        "--vocab-size", "-v",
        type=positive_int,
        help="Target vocabulary size (must be greater than 256)",
    )
    parser.add_argument(
        "--special-tokens", "-s",
        nargs="+",
        default=["<|endoftext|>"],
        help="Special tokens to include in the vocabulary",
    )
    parser.add_argument(
        "--num-workers", "-w",
        type=positive_int,
        help="Number of parallel workers for pretokenisation",
    )
    parser.add_argument(
        "--num-chunks", "-c",
        type=positive_int,
        help="Number of chunks into which the corpus is divided",
    )
    args = parser.parse_args()
    if not args.filepath.is_file():
        parser.error(f"Input file does not exist: {args.filepath}")

    # Validate training-specific arguments.
    if not args.estimate:
        if args.vocab_size is None:
            parser.error("--vocab-size is required for training")
        if args.vocab_size <= 256:
            parser.error("--vocab-size must be greater than 256")
        if args.num_workers is None:
            parser.error("--num-workers is required for training")
        if args.num_chunks is None:
            parser.error("--num-chunks is required for training")
        if args.num_workers > args.num_chunks:
            parser.error("--num-workers cannot exceed --num-chunks")

    return args


def estimate_resources(filepath: Path) -> tuple[int, int]:
    """Estimate suitable numbers of workers and chunks."""

    # Dataset information
    file_size = filepath.stat().st_size

    # Hardware information
    physical_cores = psutil.cpu_count(logical=False) or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores

    memory = psutil.virtual_memory()
    total_memory = memory.total
    available_memory = memory.available

    # Convert configuration constants into bytes.
    target_chunk_size = TARGET_CHUNK_SIZE_MB * 1024**2
    memory_reserve = MEMORY_RESERVE_GB * 1024**3

    # Estimate the number of chunks.
    num_chunks = max(
        1,
        math.ceil(file_size / target_chunk_size),
    )

    # Estimate memory requirements per worker.
    estimated_worker_memory = target_chunk_size * MEMORY_MULTIPLIER

    # Calculate memory available for BPE processing.
    usable_memory = max(
        0,
        available_memory - memory_reserve,
    )

    # Calculate memory-limited worker count.
    memory_limited_workers = (
        usable_memory // estimated_worker_memory
    )

    # Recommend workers based on CPU, memory and chunk availability.
    num_workers = max(
        1,
        min(
            physical_cores,
            num_chunks,
            memory_limited_workers,
        ),
    )

    # Print estimation report.
    print("\n" + "=" * 65)
    print(" " * 20 + "BPE RESOURCE ESTIMATOR")
    print("=" * 65)

    print("\nDATASET INFORMATION")
    print("-" * 65)
    print(f"Input file                  : {filepath}")
    print(f"File size                   : {format_bytes(file_size)}")
    print(f"Target chunk size           : {format_bytes(target_chunk_size)}")
    print(f"Recommended number of chunks: {num_chunks}")

    print("\nSYSTEM INFORMATION")
    print("-" * 65)
    print(f"Physical CPU cores          : {physical_cores}")
    print(f"Logical CPU cores           : {logical_cores}")
    print(f"Total system memory         : {format_bytes(total_memory)}")
    print(f"Currently available memory  : {format_bytes(available_memory)}")
    print(f"Reserved memory             : {format_bytes(memory_reserve)}")
    print(f"Usable memory               : {format_bytes(usable_memory)}")

    print("\nMEMORY ESTIMATION")
    print("-" * 65)
    print(f"Memory multiplier           : {MEMORY_MULTIPLIER}x")
    print(
        f"Estimated memory per worker : {format_bytes(estimated_worker_memory)}")
    print(f"Memory-limited workers       : {int(memory_limited_workers)}")
    print(f"CPU-limited workers          : {physical_cores}")
    print(f"Chunk-limited workers        : {num_chunks}")

    print(
        f"Estimated worker memory     : "
        f"{format_bytes(num_workers * estimated_worker_memory)}"
    )

    print("\nRECOMMENDED CONFIGURATION")
    print("-" * 65)
    print(f"Number of workers            : {num_workers}")
    print(f"Number of chunks             : {num_chunks}")

    if usable_memory < estimated_worker_memory:
        print(
            "\nWARNING: Available memory is below the estimated "
            "requirement for even one worker. The recommendation "
            "may exceed the memory budget."
        )

    print("\n" + "=" * 65)
    print("Resource estimation completed.")
    print("No BPE training was performed.")
    print("=" * 65 + "\n")

    return num_workers, num_chunks


class TimestampedStdout:
    """Prefix every printed line with seconds elapsed since `start`."""

    def __init__(self, stream, start: float):
        self.stream = stream
        self.start = start
        self.at_line_start = True

    def write(self, text: str) -> int:
        for piece in text.splitlines(keepends=True):
            if self.at_line_start:
                self.stream.write(f"[{time.perf_counter() - self.start:10.3f}s] ")
            self.stream.write(piece)
            self.at_line_start = piece.endswith("\n")
        return len(text)

    def flush(self) -> None:
        self.stream.flush()


def load_run_train_bpe(impl: str):
    """Import run_train_bpe from the chosen implementation.

    The returned function drops keyword arguments the implementation does not
    accept (minbpe and frequencybpe have no num_workers/num_chunks).
    """
    fn = importlib.import_module(f"cs336_basics.bpe.{impl}").run_train_bpe
    params = inspect.signature(fn).parameters

    def call(**kwargs):
        return fn(**{k: v for k, v in kwargs.items() if k in params})

    return call


def main():
    args = parse_args()

    # Estimate mode: print resource information and exit.
    if args.estimate:
        estimate_resources(args.filepath)
        return

    # Training mode.
    print("\n" + "=" * 65)
    print("BPE TRAINING CONFIGURATION")
    print("=" * 65)

    print(f"Implementation   : {args.impl}")
    print(f"Input file       : {args.filepath}")
    print(f"Vocabulary size  : {args.vocab_size}")
    print(f"Special tokens   : {args.special_tokens}")
    print(f"Number of workers: {args.num_workers}")
    print(f"Number of chunks : {args.num_chunks}")

    print("=" * 65 + "\n")

    run_train_bpe = load_run_train_bpe(args.impl)

    start = time.perf_counter()
    if args.verbose:
        sys.stdout = TimestampedStdout(sys.stdout, start)
        print("training started")

    vocab, merges = run_train_bpe(
        input_path=args.filepath,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        verbose=args.verbose,
        num_workers=args.num_workers,
        num_chunks=args.num_chunks,
    )
    elapsed = time.perf_counter() - start

    if isinstance(sys.stdout, TimestampedStdout):
        sys.stdout = sys.stdout.stream

    print("\nBPE training completed!")
    print(f"Vocabulary entries: {len(vocab)}")
    print(f"Merge operations  : {len(merges)}")
    print(f"Training time (s) : {elapsed:.3f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "wb") as f:
            pickle.dump({"vocab": vocab, "merges": merges}, f)
        print(f"Saved vocab and merges to {args.output}")


if __name__ == "__main__":
    main()
