import pytest
from pathlib import Path

from cs336_basics.bpe.minbpe import run_train_bpe as minbpe
from cs336_basics.bpe.optimalbpe import run_train_bpe as optimalbpe
from cs336_basics.bpe.parallelbpe import run_train_bpe as parallelbpe
from cs336_basics.bpe.frequencybpe import run_train_bpe as frequencybpe
from cs336_basics.bpe.incrementalbpe import run_train_bpe as incrementalbpe

ROOTPATH = Path(__file__).resolve().parent.parent

def test_minbpe():
    vocab, _ = minbpe(
        ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    assert len(vocab) == 1000
    assert set(vocab.keys()) == set(range(1000))

def test_frequencybpe():
    vocab, _ = frequencybpe(
        ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    assert len(vocab) == 1000
    assert set(vocab.keys()) == set(range(1000))


def test_parallelbpe():
    vocab, _ = parallelbpe(
        ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    assert len(vocab) == 1000
    assert set(vocab.keys()) == set(range(1000))


def test_incrementalbpe():
    vocab, _ = incrementalbpe(
        ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    assert len(vocab) == 1000
    assert set(vocab.keys()) == set(range(1000))

def test_optimalbpe():
    vocab, _ = optimalbpe(
        ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    assert len(vocab) == 1000
    assert set(vocab.keys()) == set(range(1000))

def test_bpe_determinism():
    # function to check if runs are deterministic
    results_vocab, results_merges = {}, {}

    for bpe in [minbpe, frequencybpe, parallelbpe, incrementalbpe, optimalbpe]:
        vocab, merges = bpe(
            ROOTPATH / 'tests' / 'fixtures' / 'taylorswift.txt',
            vocab_size=1000,
            special_tokens=["<|endoftext|>"],
            verbose=False,
        )
        results_vocab[bpe.__name__] = vocab
        results_merges[bpe.__name__] = merges

    assert results_vocab[minbpe.__name__] == results_vocab[frequencybpe.__name__]
    assert results_vocab[minbpe.__name__] == results_vocab[parallelbpe.__name__]
    assert results_vocab[minbpe.__name__] == results_vocab[incrementalbpe.__name__]
    assert results_vocab[minbpe.__name__] == results_vocab[optimalbpe.__name__]

    assert results_merges[minbpe.__name__] == results_merges[frequencybpe.__name__]
    assert results_merges[minbpe.__name__] == results_merges[parallelbpe.__name__]
    assert results_merges[minbpe.__name__] == results_merges[incrementalbpe.__name__]
    assert results_merges[minbpe.__name__] == results_merges[optimalbpe.__name__]

@pytest.mark.parametrize(
        ("num_chunks", "num_workers"),
        [
            (4, 2),
            (10, 2),
            (16, 4),
            (64, 4),
        ],
)
def test_parallel_chunking_deterinism(num_chunks, num_workers):
    # we might need a better .txt file to push the function to its extreme
    # ensure reproducibility if num_workers & num_chunks are varied
    corpus_path = ROOTPATH / 'tests' / 'fixtures' / "tinystories_sample_5M.txt"
    kwargs = dict(
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )
    expected_vocab, expected_merges = optimalbpe(
        input_path=corpus_path,
        num_chunks=1, 
        num_workers=1,
        **kwargs,
    )

    actual_vocab, actual_merges = optimalbpe(
        input_path=corpus_path,
        num_chunks=num_chunks,
        num_workers=num_workers,
        **kwargs,
    )

    assert actual_vocab == expected_vocab
    assert actual_merges == expected_merges

def test_find_chunk_boundaries_with_different_mini_chunk_sizes():
    # Ensure that find_chunk_boundaries produces the same
    #  boundaries with different mini_chunk_sizes
    from cs336_basics.bpe.chunking import find_chunk_boundaries
    corpus_path = ROOTPATH / 'tests' / 'fixtures' / "tinystories_sample_5M.txt"
    with open(corpus_path, "rb") as f:
        boundaries_4096 = find_chunk_boundaries(
            file=f,
            desired_num_chunks=10,
            split_special_token=b'<|endoftext|>',
            mini_chunk_size=4096,
        )
        f.seek(0)
        boundaries_1 = find_chunk_boundaries(
            file=f,
            desired_num_chunks=10,
            split_special_token=b'<|endoftext|>',
            mini_chunk_size=1,
        )
    assert boundaries_4096 == boundaries_1