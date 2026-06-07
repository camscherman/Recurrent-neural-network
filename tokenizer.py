from typing import List

from vocabulary import Vocabulary


class Tokenizer:
    """Converts sentences to token-id sequences and back."""

    def __init__(self, vocabulary: Vocabulary) -> None:
        self._vocab = vocabulary

    def encode(self, sentence: str, add_special_tokens: bool = True) -> List[int]:
        tokens = sentence.lower().strip().split()
        ids = [self._vocab.token_to_id(t) for t in tokens]
        if add_special_tokens:
            ids = [self._vocab.bos_id] + ids + [self._vocab.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        specials = {self._vocab.PAD_TOKEN, self._vocab.BOS_TOKEN, self._vocab.EOS_TOKEN}
        tokens = [self._vocab.id_to_token(i) for i in ids]
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in specials]
        return " ".join(tokens)

    def encode_batch(
        self,
        sentences: List[str],
        add_special_tokens: bool = True,
        pad: bool = True,
    ) -> List[List[int]]:
        encoded = [self.encode(s, add_special_tokens) for s in sentences]
        if pad:
            max_len = max(len(e) for e in encoded)
            pad_id = self._vocab.pad_id
            encoded = [e + [pad_id] * (max_len - len(e)) for e in encoded]
        return encoded
