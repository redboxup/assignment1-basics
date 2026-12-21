
import math
import psutil
import argparse
from pathlib import Path

from cs336_basics.bpe.optimalbpe import run_train_bpe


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

    print(f"Input file       : {args.filepath}")
    print(f"Vocabulary size  : {args.vocab_size}")
    print(f"Special tokens   : {args.special_tokens}")
    print(f"Number of workers: {args.num_workers}")
    print(f"Number of chunks : {args.num_chunks}")

    print("=" * 65 + "\n")

    vocab, merges = run_train_bpe(
        input_path=args.filepath,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        verbose=True,
        num_workers=args.num_workers,
        num_chunks=args.num_chunks,
    )

    print("\nBPE training completed!")
    print(f"Vocabulary entries: {len(vocab)}")
    print(f"Merge operations  : {len(merges)}")


if __name__ == "__main__":
    main()
