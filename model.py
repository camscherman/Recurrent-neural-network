import torch
import torch.nn as nn


class ElmanRNN(nn.Module):
    """
    Elman RNN language model.

    Architecture: Embedding → RNN (tanh) → Linear projection → vocabulary logits.
    The RNN is an Elman network: h_t = tanh(W_xh · x_t + W_hh · h_{t-1} + b).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 3,
        hidden_size: int = 32,
        num_layers: int = 1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.output_projection = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        token_ids: torch.Tensor,            # (batch, seq_len)
        hidden: torch.Tensor | None = None, # (num_layers, batch, hidden_size)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)          # (batch, seq_len, embed_dim)
        rnn_out, hidden = self.rnn(embedded, hidden)  # (batch, seq_len, hidden_size)
        logits = self.output_projection(rnn_out)      # (batch, seq_len, vocab_size)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
