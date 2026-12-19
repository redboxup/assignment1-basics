from pathlib import Path

from cs336_basics.bpe.incrementalbpe import run_train_bpe

ROOTPATH = Path(__file__).resolve().parent.parent

def test_run_train_bpe():
    # test to see if we can run without errors
    run_train_bpe(
        ROOTPATH / 'data' / 'TaylorSwiftWiki' / 'taylorswift.txt',
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
        verbose=False,
    )

