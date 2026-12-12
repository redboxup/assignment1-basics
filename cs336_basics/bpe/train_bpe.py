import regex as re
from collections import Counter, defaultdict

def pretokenize(text: str, special_tokens: list[str]) -> dict[str, int]:
    """Split text into pre-tokens (never across special tokens) and count each unique one."""
    # we want to do special tokens longest first, now why is that :think emoji(?)
    special_tokens = sorted(special_tokens, key=len, reverse=True)

    pattern = "|".join(map(re.escape, special_tokens))
    chunks = re.split(f"({pattern})", text) if pattern else [text]
    pretokens = []

    for chunk in chunks:
        if chunk in special_tokens:
            continue

        tokens = re.findall(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            chunk
        )
        pretokens.extend(tokens)
    return Counter(pretokens)


def to_byte_sequences(pretoken_counts: dict[str, int]) -> dict[tuple[bytes, ...], int]:
    """Represent each pre-token as a tuple of single-byte tokens, keeping its count."""
    seq_counts = {}
    for pretoken_str, freq in pretoken_counts.items():
        pretoken_utf = pretoken_str.encode("utf-8")
        seq_counts[
            tuple(pretoken_utf[i:i+1] for i in range(len(pretoken_utf)))
        ] = freq
    return seq_counts


def init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """IDs 0-255 map to the 256 single bytes; special tokens get the next IDs."""
    vocab = {}

    for i in range(256):
        vocab[i] = bytes([i])

    for idx, special_token in enumerate(special_tokens):
        vocab[idx+256] = special_token.encode("utf-8")
    return vocab


def count_pairs(seq_counts: dict[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    """Count adjacent token pairs, weighted by each sequence's count."""
    pair_counts = defaultdict(int)
    for sequence, counts in seq_counts.items():
        for i in range(len(sequence)-1):
            pair = (sequence[i], sequence[i+1])
            pair_counts[pair] += counts
    return dict(pair_counts)

def select_pair(pair_counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    """Return the most frequent pair; break ties deterministically."""
    # return max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
    return max(pair_counts.items(), key= lambda item: (item[1], item[0]))[0]

def merge_pair(seq_counts: dict[tuple[bytes, ...], int],
               pair: tuple[bytes, bytes]) -> dict[tuple[bytes, ...], int]:
    """Replace every occurrence of `pair` in every sequence with the merged token."""
    new_seq_counts = defaultdict(int)

    for seq, freq in seq_counts.items():
        i = 0
        new_seq = []
        seq_len = len(seq)

        while i < seq_len:
            if i + 1 < len(seq) and pair[0] == seq[i] and pair[1] == seq[i+1]:
                new_seq.append(seq[i] + seq[i+1])
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        new_seq_counts[tuple(new_seq)] += freq

    return dict(new_seq_counts)


def train_bpe(text: str, vocab_size: int, special_tokens: list[str]
              ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Run the full pipeline; return (vocab, ordered merges)."""

def main() -> None:
    """Thin entry point: read input/config, call train_bpe, save or print the result."""