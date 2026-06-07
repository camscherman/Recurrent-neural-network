from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List


class POS(Enum):
    NOUN = auto()
    VERB = auto()
    ADJECTIVE = auto()
    SPECIAL = auto()


@dataclass(frozen=True)
class Word:
    token: str
    pos: POS


class Vocabulary:
    """30-word vocabulary: 10 nouns, 10 verbs, 10 adjectives, plus 3 special tokens."""

    NOUNS: List[str] = [
        "dog", "man", "woman", "fish", "bird",
        "child", "food", "water", "world", "time",
    ]
    VERBS: List[str] = [
        "run", "eat", "bite", "see", "find",
        "give", "take", "walk", "love", "make",
    ]
    ADJECTIVES: List[str] = [
        "big", "small", "good", "bad", "fast",
        "old", "new", "hot", "cold", "long",
    ]

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    def __init__(self) -> None:
        self._words: List[Word] = []
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}
        self._pos_map: Dict[str, POS] = {}
        self._build()

    def _build(self) -> None:
        entries = (
            [(t, POS.SPECIAL) for t in (self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN)]
            + [(t, POS.NOUN) for t in self.NOUNS]
            + [(t, POS.VERB) for t in self.VERBS]
            + [(t, POS.ADJECTIVE) for t in self.ADJECTIVES]
        )
        for idx, (token, pos) in enumerate(entries):
            word = Word(token=token, pos=pos)
            self._words.append(word)
            self._token_to_id[token] = idx
            self._id_to_token[idx] = token
            self._pos_map[token] = pos

    def __len__(self) -> int:
        return len(self._words)

    def token_to_id(self, token: str) -> int:
        return self._token_to_id[token]

    def id_to_token(self, idx: int) -> str:
        return self._id_to_token[idx]

    def pos_of(self, token: str) -> POS:
        return self._pos_map[token]

    @property
    def pad_id(self) -> int:
        return self._token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self._token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[self.EOS_TOKEN]

    @property
    def nouns(self) -> List[str]:
        return list(self.NOUNS)

    @property
    def verbs(self) -> List[str]:
        return list(self.VERBS)

    @property
    def adjectives(self) -> List[str]:
        return list(self.ADJECTIVES)
