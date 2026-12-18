import os
import regex as re
from pathlib import Path
from collections import Counter


def get_pair_counts(pretoken_bytes: list[list[bytes]]) -> Counter[tuple[bytes, bytes]]:
    """
    Function to take as input pretokens and return a pair-counter
    """
    pair_counter = Counter()
    for pretoken in pretoken_bytes:
        pair_counter.update(zip(pretoken, pretoken[1:]))
    return pair_counter


def merge(pretoken_bytes: list[list[bytes]], pair: tuple[bytes, bytes], new_token: bytes) -> list[list[bytes]]:
    """
    Replace all occurrences of the pair of bytes with the new_token/merged byte
    """
    new_pretoken_bytes: list[list[bytes]] = []

    for pretoken in pretoken_bytes:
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
        new_pretoken_bytes.append(merged_pretoken)

    return new_pretoken_bytes


def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        verbose: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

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
    pretoken_bytes: list[list[bytes]] = []
    for word in pretokens:
        word_bytes = word.encode("utf-8")
        pretoken_bytes.append([word_bytes[i:i+1] for i in range(len(word))])

    # bpe algorithm
    for i in range(num_merges):
        # get adjacent byte-pair counts
        pair_counts = get_pair_counts(pretoken_bytes=pretoken_bytes)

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
        pretoken_bytes = merge(pretoken_bytes, pair=maxfreq_pair, new_token=new_token)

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