import os
import regex as re
from collections import Counter


def get_pair_counts(pretoken_counts: Counter[tuple[bytes, ...]]) -> dict[tuple[bytes, bytes], int]:
    """
    Function to take as input pretoken_counts and return a pair-counter
    """
    pair_counter = {}
    for pretoken, counts in pretoken_counts.items():
        for pair in zip(pretoken, pretoken[1:]):
            pair_counter[pair] = counts + pair_counter.get(pair, 0)
    return pair_counter


def merge(
        pretoken_counts: Counter[tuple[bytes, ...]],
        pair: tuple[bytes, bytes],
        new_token: bytes,
    ) -> Counter[tuple[bytes, ...]]:
    """
    Replace all occurrences of the pair of bytes with the new_token/merged byte
    """
    new_pretoken_counts: Counter[tuple[bytes, ...]] = Counter()

    for pretoken, counts in pretoken_counts.items():
        i = 0
        merged_pretoken = []
        pretoken_len = len(pretoken)
        while i < pretoken_len:
            if i + 1 < pretoken_len and pair[0] == pretoken[i] and pair[1] == pretoken[i+1]:
                merged_pretoken.append(new_token)
                i += 2
            else:
                merged_pretoken.append(pretoken[i])
                i += 1
        new_pretoken_counts[tuple(merged_pretoken)] = counts

    return new_pretoken_counts


def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        verbose: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Trains a byte-level BPE tokenizer using pretoken frequency compression.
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

    # naive method load entire text corpus to memory
    text = open(input_path, "r", encoding="utf-8").read()

    # sequential (naive) pretokenisation
    valid_special_tokens = [token for token in special_tokens if token]
    if not valid_special_tokens:
        raise ValueError(
            "special_tokens must contain at least one non-empty token; "
            f"got {special_tokens!r}"
        )
    segment_pat = "|".join(
        re.escape(token)
        for token in sorted(special_tokens, key=len, reverse=True)
    )
    pretoken_pat = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pretoken_re = re.compile(pretoken_pat)

    segments = re.split(segment_pat, text)
    pretoken_bytes: list[list[bytes]] = []
    for segment in segments:
        if not segment:
            continue
        for word in pretoken_re.findall(segment):
            pretoken_bytes.append(tuple(bytes([b]) for b in word.encode("utf-8")))

    # store unique pretoken with frequencies instead of repeatedly storing every ocurrence
    pretoken_counts: Counter[tuple[bytes, ...]] = Counter(pretoken_bytes)

    # bpe algorithm
    for i in range(num_merges):
        # get adjacent byte-pair counts
        pair_counts = get_pair_counts(pretoken_counts)

        # byte-pair with max pair frequency with
        # deterministic tie-breaks using greatest lexicographical pair
        maxfreq_pair, maxfreq = max(
            pair_counts.items(),
            key=lambda pair: (pair[1], pair[0])
        )

        # mint a new token
        merges.append(maxfreq_pair)
        new_token: bytes = maxfreq_pair[0] + maxfreq_pair[1]
        new_token_id: int = i + 256
        vocab[new_token_id] = new_token

        # merge
        pretoken_counts = merge(pretoken_counts, pair=maxfreq_pair, new_token=new_token)

        if verbose:
            message = (
                f"merge {i+1}/{num_merges}: {maxfreq_pair} -> {new_token} " + 
                f"had {maxfreq} occurrences"
            )
            print(message)

    return vocab, merges