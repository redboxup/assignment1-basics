import os
import regex as re
from collections import Counter

from cs336_basics.bpe.counters import IncrementalPairCounter
from cs336_basics.bpe.chunking import (
    find_chunk_boundaries,
    parallel_process_chunks,
)


def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        verbose: bool = False,
        num_chunks: int = 1,
        num_workers: int = 1,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer using incremental pair counting.

    The input corpus is divided into chunks and pretokenised in parallel.
    Pretoken frequencies are aggregated into a Counter, which is used to
    initialise an IncrementalPairCounter.

    At each merge iteration, the most frequent adjacent byte pair is
    retrieved from the incremental pair counter. Ties are broken
    deterministically using the lexicographically greatest pair. After
    selecting a pair, the counter incrementally updates the affected pair
    frequencies rather than recomputing them across the entire corpus.
    """

    # create vocab dictionary and merges list
    if vocab_size <= 256:
        raise ValueError(f"Initialised {vocab_size=}, has to be greater than 256")
    num_merges = vocab_size - 256 - len(special_tokens)
    vocab = {i: bytes([i]) for i in range(256)}
    for i, special_token in enumerate(special_tokens):
        special_token_id = i + vocab_size - len(special_tokens)
        vocab[special_token_id] = special_token.encode("utf-8")
    merges = []

    # chunk the entire text corpus
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            file=f,
            desired_num_chunks=num_chunks,
            split_special_token=b'<|endoftext|>'
        )

    # parallelise the pretokenisation propcess
    segment_pat = "|".join(
        re.escape(token)
        for token in sorted(special_tokens, key=len, reverse=True)
    )
    segment_re = re.compile(segment_pat)
    pretoken_pat = (
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}2]+|\s+(?!\S)|\s+"""
    )
    pretoken_re = re.compile(pretoken_pat)

    pretoken_counts: Counter[tuple[bytes]] = parallel_process_chunks(
        input_path=input_path,
        pretoken_pattern = pretoken_re,
        segment_pattern = segment_re,
        boundaries=boundaries,
        num_workers=num_workers,
    )

    # initialise incremental pair counter
    counter = IncrementalPairCounter(pretoken_counts)

    # bpe algorithm
    for i in range(num_merges):
        pair_counts = counter.get_pair_counts()

        # byte-pair with max pair frequence with
        # deterministic tie-breaks using greatest lexicographical pair
        maxfreq_pair, maxfreq = max(
            pair_counts.items(),
            key=lambda pair: (pair[1], pair[0]),
            default=(None, None),
        )
        if maxfreq_pair is None:
            raise RuntimeError(f"No pairs available at merge iteration {i+1}")

        # mint a new token
        merges.append(maxfreq_pair)
        new_token: bytes = maxfreq_pair[0] + maxfreq_pair[1]
        new_token_id: int = i + 256
        vocab[new_token_id] = new_token

        # merge
        counter.merge(pair=maxfreq_pair, new_token=new_token)

        if verbose:
            message = (
                f"merge {i+1}/{num_merges}: {maxfreq_pair} -> {new_token} " + 
                f"had {maxfreq} occurrences"
            )
            print(message)

    return vocab, merges