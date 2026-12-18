import os
import regex as re
from pathlib import Path
from collections import Counter

from counters import IncrementalPairCounter
from chunking import find_chunk_boundaries, parallel_process_chunks


def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        verbose: bool = False,
        num_chunks: int = 1,
        num_workers: int = 1,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Add frequency compression to the minimal implementation
    so that it ends up taking less space in memory
    and while merging we don't have to iterate over the entire
    text sequence and we only have to iterate over the
    pair of dictionaries
    """

    # create vocab dictionary and merges list
    if vocab_size <= 256:
        raise ValueError(f"Initialised {vocab_size=}, has to be greater than 256")
    num_merges = vocab_size - 256
    vocab = {i: bytes([i]) for i in range(256)}
    for i, special_token in enumerate(special_tokens):
        special_token_id = i + vocab_size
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
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    compiled_pattern = re.compile(PAT)
    pretoken_counts: Counter[tuple[bytes]] = parallel_process_chunks(
        input_path=input_path,
        compiled_pattern=compiled_pattern,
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
            key=lambda pair: (pair[1], pair[0])
        )
        if maxfreq_pair is None:
            break

        # mint a new token
        merges.append(maxfreq_pair)
        new_token: bytes = maxfreq_pair[0] + maxfreq_pair[1]
        new_token_id: int = i + 256
        vocab[new_token_id] = new_token

        # merge
        pretoken_counts = counter.merge(pair=maxfreq_pair, new_token=new_token)

        if verbose:
            message = (
                f"merge {i+1}/{num_merges}: {maxfreq_pair} -> {new_token} " + 
                f"had {maxfreq} occurrences"
            )
            print(message)

    return vocab, merges


if __name__ == "__main__":
    PATH = Path('/Users/anudeep/Desktop/stuff/pytorch-projects/assignment1-basics')
    vocab, merges = run_train_bpe(
            PATH / 'data' / 'TaylorSwiftWiki' / 'taylorswift.txt',
            vocab_size=1000,
            special_tokens=['<|endoftext|>'],
            verbose=True,
            num_chunks=4,
            num_workers=2,
    )
