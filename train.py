import argparse
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from vocabulary import Vocabulary
from tokenizer import Tokenizer
from corpus_generator import CorpusGenerator
from model import ElmanRNN


class LanguageModelDataset(Dataset):
    """
    Each item is (input_ids, target_ids).
    Targets are input_ids shifted left by one position (next-token prediction).
    """

    def __init__(self, sentences: list[str], tokenizer: Tokenizer) -> None:
        self._sequences = [
            torch.tensor(tokenizer.encode(s), dtype=torch.long)
            for s in sentences
        ]

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self._sequences[idx]
        return seq[:-1], seq[1:]


def _collate(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)
    padded_inputs = torch.stack([
        nn.functional.pad(x, (0, max_len - x.size(0)), value=pad_id)
        for x in inputs
    ])
    # CrossEntropyLoss skips positions with target == -100
    padded_targets = torch.stack([
        nn.functional.pad(x, (0, max_len - x.size(0)), value=-100)
        for x in targets
    ])
    return padded_inputs, padded_targets


class Trainer:
    def __init__(
        self,
        model: ElmanRNN,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        self._model = model
        self._optimizer = optimizer
        self._criterion = criterion
        self._device = device

    def train_epoch(self, loader: DataLoader) -> float:
        self._model.train()
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            hidden = self._model.init_hidden(inputs.size(0), self._device)

            self._optimizer.zero_grad()
            logits, _ = self._model(inputs, hidden)
            loss = self._criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
            self._optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    def fit(self, loader: DataLoader, epochs: int) -> None:
        log_every = max(1, epochs // 10)
        for epoch in range(1, epochs + 1):
            loss = self.train_epoch(loader)
            if epoch == 1 or epoch % log_every == 0:
                print(f"Epoch {epoch:4d}/{epochs}  loss={loss:.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Elman RNN language model.")
    p.add_argument("--corpus", type=Path, default=Path("corpus.txt"),
                   help="Path to corpus file (generated if missing).")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--hidden-size", type=int, default=32)
    p.add_argument("--embedding-dim", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", type=Path, default=None,
                   help="Save trained model weights to this path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    vocab = Vocabulary()
    tokenizer = Tokenizer(vocab)

    if args.corpus.exists():
        sentences = CorpusGenerator.load(args.corpus)
        print(f"Loaded {len(sentences)} sentences from {args.corpus}")
    else:
        print("Corpus not found — generating 500 sentences...")
        generator = CorpusGenerator(vocab, seed=args.seed)
        sentences = generator.generate(500)
        generator.save(sentences, args.corpus)
        print(f"Saved corpus to {args.corpus}")

    dataset = LanguageModelDataset(sentences, tokenizer)
    collate_fn = partial(_collate, pad_id=vocab.pad_id)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ElmanRNN(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        pad_id=vocab.pad_id,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    trainer = Trainer(model, optimizer, criterion, device)

    print(f"Vocabulary size : {len(vocab)}")
    print(f"Sentences       : {len(dataset)}")
    print(f"Device          : {device}")
    print(f"Model params    : {sum(p.numel() for p in model.parameters())}")
    print()
    trainer.fit(loader, args.epochs)

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"\nModel saved to {args.save}")


if __name__ == "__main__":
    main()
