import os
import regex as re
from typing import BinaryIO
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    if not isinstance(split_special_token, bytes):
        message = (
            f"The expected type of split_special token is 'bytes'"
            f"but found '{type(split_special_token)}', instead"
        )
        raise TypeError(message)

    if len(split_special_token) == 0:
        raise ValueError("'split_special_token' cannot be an empty bytes string")

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        previous_tail = b'' # maintain an overlap for mini-chunks
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            mini_chunk = previous_tail + mini_chunk # add previous overlap

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at - len(previous_tail)
                break
            previous_tail = mini_chunk[-(len(split_special_token) - 1):]
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(
        input_path: str,
        pretoken_pattern: re.Pattern,
        segment_pattern: re.Pattern,
        start: int,
        end: int,
    ) -> Counter[tuple[bytes, ...]]:
    """Process each chunk of the text-corpus."""

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start)

    text = chunk.decode("utf-8")
    segments = segment_pattern.split(text)
    local_counter: Counter[tuple[bytes, ...]] = Counter()

    for segment in segments:
        if not segment:
            continue
        for word in pretoken_pattern.findall(segment):
            word_bytes = tuple(bytes([b]) for b in word.encode("utf-8"))
            local_counter[word_bytes] += 1

    return local_counter


def parallel_process_chunks(
        input_path: str,
        pretoken_pattern: re.Pattern,
        segment_pattern: re.Pattern,
        boundaries: list[int],
        num_workers: int = 4,
    ) -> Counter[bytes]:
    """Process chunks in parallel and aggregate their counters."""

    chunks = list(zip(boundaries[:-1], boundaries[1:]))
    global_counter = Counter()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        counters = executor.map(
            process_chunk,
            [input_path] * len(chunks),
            [pretoken_pattern] * len(chunks),
            [segment_pattern] * len(chunks),
            [start for start, _ in chunks],
            [end for _, end in chunks],
        )
        for counter in counters:
            global_counter.update(counter)

    return global_counter
