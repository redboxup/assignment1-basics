import os
import regex as re
from pathlib import Path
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

    # naive method load entire text corpus to memory
    text = open(input_path, "r", encoding="utf-8").read()
    text = text.replace('<|endoftext|>', "")

    # naive pretokenisation, sequential + everything in memory
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    compiled_pattern = re.compile(PAT)
    pretokens: list[str] = re.findall(compiled_pattern, text)
    pretoken_bytes: list[tuple[bytes, ...]] = []
    for word in pretokens:
        word_bytes = word.encode("utf-8")
        pretoken_bytes.append(tuple(word_bytes[i:i+1] for i in range(len(word))))

    # store unique pretoken with frequencies instead of repeatedly storing every ocurrence
    pretoken_counts: Counter[tuple[bytes, ...]] = Counter(pretoken_bytes)

    # bpe algorithm
    for i in range(num_merges):
        # get adjacent byte-pair counts
        pair_counts = get_pair_counts(pretoken_counts)

        # byte-pair with max pair frequence with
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


if __name__ == "__main__":
    PATH = Path('/Users/anudeep/Desktop/stuff/pytorch-projects/assignment1-basics')
    vocab, merges = run_train_bpe(
            PATH / 'data' / 'TaylorSwiftWiki' / 'taylorswift.txt',
            vocab_size=1000,
            special_tokens=['<|endoftext|>'],
            verbose=True,
    )
