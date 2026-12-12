import os
from minbpe import MinBPETokenizer

# min-bpe tokenizer
def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    tokenization using minbpe, baseline
    """
    text = open(input_path, "r", encoding="utf-8").read()
    tokenizer = MinBPETokenizer()
    tokenizer.train(text, vocab_size=vocab_size, verbose=False)
    return tokenizer.vocab, tokenizer.merges

