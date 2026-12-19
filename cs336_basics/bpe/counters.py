import heapq
from collections import defaultdict, Counter

class ReverseLex:
    """
    Wrapper to reverse the lexicographical ordering of token pairs.

    Python's heapq implements a min-heap. We use negative pair counts
    to prioritise higher-frequency pairs, but for equal frequencies,
    we want the lexicographically greater pair to take priority.

    This wrapper reverses the default comparison so that lexicographically
    greater pairs are treated as smaller by the heap.

    This allows us to use the heap's default ordering to implement
    BPE's tie-breaking rule without modifying the original byte pairs.
    """
    def __init__(self, pair):
        self.pair = pair

    def __lt__(self, other):
        return self.pair > other.pair


class IncrementalPairCounter:
    """
    Maintains weighted frequencies of adjacent token pairs across
    pretokens and incrementally updates them after each BPE merge.

    Each unique pretoken is assigned a word ID and stored as a
    sequence of token IDs along with its frequency.

    Two indexes are maintained:
        1. pair_counts: Total weighted frequency of each adjacent pair.
        2. pair_to_words: Word IDs containing each adjacent pair.

    When a pair is merged, only words containing that pair are
    updated. Their old pair contributions are removed, the merge
    is applied, and their new pair contributions are added.

    This avoids recomputing pair frequencies across the entire
    dataset after every merge.
    """
    def __init__(self, pretoken_counts: Counter[bytes]):
        # self.words: word_id -> [bytes, ...]
        self.words = {}

        # self.word_freq: word_id -> counts
        self.word_freq = {}

        # self.pair_counts: (bytes, bytes) -> counts
        self.pair_counts = defaultdict(int)

        # self.pair_to_words: (bytes, bytes) -> {word_ids, ...}
        self.pair_to_words = defaultdict(set)

        self._build_index(pretoken_counts)

    def _build_index(self, pretoken_counts: Counter[bytes]) -> None:
        for word_id, (pretoken, freq) in enumerate(pretoken_counts.items()):
            word = list(pretoken)
            self.words[word_id] = word
            self.word_freq[word_id] = freq
            self._add_word(word_id)

    def _add_word(self, word_id: int) -> None:
        # add a pair's contribution to pair_counts global counter
        # add all adjacent pairs of word to pair-to-words dict/mapping
        word = self.words[word_id]
        freq = self.word_freq[word_id]
        pair_occurrences = Counter(zip(word, word[1:]))

        for pair, count in pair_occurrences.items():
            self.pair_counts[pair] += count * freq
            self.pair_to_words[pair].add(word_id)

    def _remove_word(self, word_id: int) -> None:
        # remove pair's contribution to pair_counts global counter
        # remove pair from pair-to-words dict/mapping
        word = self.words[word_id]
        freq = self.word_freq[word_id]
        pair_occurrences = Counter(zip(word, word[1:]))

        for pair, count in pair_occurrences.items():
            self.pair_to_words[pair].discard(word_id)
            self.pair_counts[pair] -= count * freq

            if self.pair_counts[pair] == 0:
                del self.pair_counts[pair]
                del self.pair_to_words[pair]

    @staticmethod
    def _merge_word(word: list[bytes], pair: tuple[bytes, bytes], new_token: bytes):
        a, b = pair
        result = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and word[i] == a and word[i+1] == b:
                result.append(new_token)
                i += 2
            else:
                result.append(word[i])
                i += 1
        return result

    def merge(self, pair: tuple[bytes, bytes], new_token: bytes) -> None:
        # Identify affected words
        affected_words = list(self.pair_to_words.get(pair, set()))

        # Remove their old pair contributions
        for word_id in affected_words:
            self._remove_word(word_id)

        # Perform the actual merge
        for word_id in affected_words:
            self.words[word_id] = self._merge_word(
                self.words[word_id],
                pair,
                new_token
            )

        # Add their new pair contributions
        for word_id in affected_words:
            self._add_word(word_id)

    def get_words(self):
        return self.words

    def get_pair_counts(self):
        return self.pair_counts


class HeapPairCounter(IncrementalPairCounter):
    """
    Extends IncrementalPairCounter with heap-based maximum pair retrieval.

    Maintains a max-heap of adjacent token pairs ordered by their
    weighted frequencies. Whenever pair frequencies are updated,
    new entries are pushed onto the heap.

    Since updating an existing heap entry is expensive, stale entries
    are handled lazily during maximum-pair retrieval. Entries whose
    frequencies no longer match pair_counts are discarded.

    The heap is periodically rebuilt to prevent stale entries from
    accumulating excessively.

    This reduces the cost of repeatedly retrieving the most frequent
    pair without changing the underlying incremental counting logic.
    """
    def __init__(self, pretoken_counts: Counter[tuple[bytes]], verbose:bool=True):
        self.pair_heap = []
        super().__init__(pretoken_counts=pretoken_counts)
        self.verbose = verbose

    def _add_word(self, word_id: int) -> None:
        # add a pair's contribution to pair_counts global counter
        # add all adjacent pairs of word to pair-to-words dict/mapping
        word = self.words[word_id]
        freq = self.word_freq[word_id]
        pair_occurrences = Counter(zip(word, word[1:]))

        for pair, count in pair_occurrences.items():
            self.pair_counts[pair] += count * freq
            self.pair_to_words[pair].add(word_id)

            heapq.heappush(
                self.pair_heap,
                (-self.pair_counts[pair], ReverseLex(pair))
            )

    def _remove_word(self, word_id: int) -> None:
        # remove pair's contribution to pair_counts global counter
        # remove pair from pair-to-words dict/mapping
        word = self.words[word_id]
        freq = self.word_freq[word_id]
        pair_occurrences = Counter(zip(word, word[1:]))

        for pair, count in pair_occurrences.items():
            self.pair_to_words[pair].discard(word_id)
            self.pair_counts[pair] -= count * freq

            if self.pair_counts[pair] == 0:
                del self.pair_counts[pair]
                del self.pair_to_words[pair]
            else:
                heapq.heappush(
                    self.pair_heap,
                    (-self.pair_counts[pair], ReverseLex(pair))
                )

    def _rebuild_heap(self):
        self.pair_heap = [
            (-count, ReverseLex(pair))
            for pair, count in self.pair_counts.items()
        ]
        heapq.heapify(self.pair_heap)

    def get_maxfreq_pair(self) -> tuple[tuple[bytes, bytes], int] | None:
        while self.pair_heap:
            neg_count, reverse_pair = self.pair_heap[0]
            pair = reverse_pair.pair

            if self.pair_counts.get(pair) == -neg_count:
                return pair, -neg_count

            heapq.heappop(self.pair_heap)

        return None

    def merge(self, pair: tuple[bytes, bytes], new_token: bytes) -> None:
        super().merge(pair, new_token)

        # rebuild heap if too many stale entiries accumulate
        if len(self.pair_heap) > 2 * len(self.pair_counts) + 10000:
            if self.verbose:
                    print(
                        f"Rebuilding heap: {len(self.pair_heap)=}, "
                        f"{len(self.pair_counts)=}"
                    )
            self._rebuild_heap()
