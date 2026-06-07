import random
from pathlib import Path
from typing import List, Sequence

from vocabulary import Vocabulary


# Each pattern is a sequence of POS tags: "N"=noun, "V"=verb, "A"=adjective.
# Patterns model the grammar from the spec:
#   subject NP = (A?) N
#   predicate  = V (object NP)? | A
#   object NP  = (A?) N
_PATTERNS: List[List[str]] = [
    # intransitive: subject + verb
    ["N", "V"],
    ["A", "N", "V"],
    # predicate adjective: subject is [adj]
    ["N", "A"],
    ["A", "N", "A"],
    # transitive: subject + verb + direct object
    ["N", "V", "N"],
    ["N", "V", "A", "N"],
    ["A", "N", "V", "N"],
    ["A", "N", "V", "A", "N"],
    # ditransitive: subject + verb + indirect obj + direct obj
    ["N", "V", "N", "N"],
    ["A", "N", "V", "N", "N"],
    ["A", "N", "V", "A", "N", "N"],
    ["A", "N", "V", "N", "A", "N"],
]


class CorpusGenerator:
    def __init__(self, vocabulary: Vocabulary, seed: int = 42) -> None:
        self._vocab = vocabulary
        self._rng = random.Random(seed)

    def _fill(self, pattern: Sequence[str]) -> str:
        words: List[str] = []
        for tag in pattern:
            if tag == "N":
                words.append(self._rng.choice(self._vocab.nouns))
            elif tag == "V":
                words.append(self._rng.choice(self._vocab.verbs))
            elif tag == "A":
                words.append(self._rng.choice(self._vocab.adjectives))
        return " ".join(words)

    def generate(self, n: int = 500) -> List[str]:
        sentences: set[str] = set()
        max_attempts = n * 50
        attempts = 0
        while len(sentences) < n and attempts < max_attempts:
            pattern = self._rng.choice(_PATTERNS)
            sentences.add(self._fill(pattern))
            attempts += 1
        if len(sentences) < n:
            raise RuntimeError(
                f"Only generated {len(sentences)}/{n} unique sentences after "
                f"{max_attempts} attempts. Add more vocabulary or patterns."
            )
        return list(sentences)

    def save(self, sentences: List[str], path: str | Path) -> None:
        Path(path).write_text("\n".join(sentences) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> List[str]:
        return [
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
