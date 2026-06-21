"""
Sequence model implementations: Vanilla RNN, LSTM, GRU, and Seq2Seq.

Design principles:
- All cell types (rnn / lstm / gru) share the same Encoder / Decoder interface.
- Hidden sizes and number of layers are consistent across comparisons.
- Dropout is applied between stacked RNN layers (num_layers > 1).
"""
import random
import torch
import torch.nn as nn
from src.rnn.data import SOS_IDX, EOS_IDX, PAD_IDX


# --------------------------------------------------------------------------- #
# Encoder                                                                      #
# --------------------------------------------------------------------------- #

class Encoder(nn.Module):
    """
    Encodes a source sequence into a fixed-size context vector (last hidden state).

    Args:
        vocab_size  : Source vocabulary size.
        embed_size  : Embedding dimension.
        hidden_size : RNN hidden dimension.
        num_layers  : Number of stacked RNN layers.
        dropout     : Dropout probability (applied between layers).
        cell_type   : One of 'rnn', 'lstm', 'gru'.
    """
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers,
                 dropout, cell_type='lstm'):
        super().__init__()
        self.cell_type = cell_type.lower()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_IDX)

        rnn_drop = dropout if num_layers > 1 else 0.0
        rnn_cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[self.cell_type]
        self.rnn = rnn_cls(embed_size, hidden_size, num_layers=num_layers,
                           dropout=rnn_drop, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths=None):
        """
        src : (batch, src_len)
        Returns encoder_outputs (batch, src_len, hidden),
                hidden (for LSTM: (h_n, c_n), else h_n).
        """
        embedded = self.dropout(self.embedding(src))   # (B, L, E)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden


# --------------------------------------------------------------------------- #
# Decoder                                                                      #
# --------------------------------------------------------------------------- #

class Decoder(nn.Module):
    """
    Auto-regressive decoder. At each step it receives one token and
    produces the next-token logits.

    Args:
        vocab_size  : Target vocabulary size.
        embed_size  : Embedding dimension (can differ from encoder's).
        hidden_size : Must match the encoder's hidden_size.
        num_layers  : Must match the encoder's num_layers.
        dropout     : Dropout probability.
        cell_type   : Same family as the encoder.
    """
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers,
                 dropout, cell_type='lstm'):
        super().__init__()
        self.cell_type = cell_type.lower()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_IDX)

        rnn_drop = dropout if num_layers > 1 else 0.0
        rnn_cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[self.cell_type]
        self.rnn = rnn_cls(embed_size, hidden_size, num_layers=num_layers,
                           dropout=rnn_drop, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden):
        """
        tgt_token : (batch,)   – current input token ids
        hidden    : encoder or previous step's hidden state
        Returns logits (batch, vocab_size), new hidden state.
        """
        token = tgt_token.unsqueeze(1)                # (B, 1)
        embedded = self.dropout(self.embedding(token)) # (B, 1, E)
        output, hidden = self.rnn(embedded, hidden)    # output: (B, 1, H)
        logits = self.fc_out(output.squeeze(1))        # (B, vocab)
        return logits, hidden


# --------------------------------------------------------------------------- #
# Seq2Seq                                                                      #
# --------------------------------------------------------------------------- #

class Seq2Seq(nn.Module):
    """
    Full Encoder–Decoder sequence-to-sequence model.

    Pipeline:
        source → Encoder → context vector → Decoder (with teacher forcing)
                                                     → target logits
    """
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        src : (batch, src_len)
        tgt : (batch, tgt_len)   – includes <SOS> at position 0
        Returns all_logits of shape (batch, tgt_len-1, tgt_vocab_size).
        """
        batch_size, tgt_len = tgt.shape
        tgt_vocab_size = self.decoder.fc_out.out_features

        all_logits = torch.zeros(batch_size, tgt_len - 1, tgt_vocab_size,
                                 device=self.device)

        _, hidden = self.encoder(src)
        dec_input = tgt[:, 0]   # <SOS> token for every item in batch

        for t in range(1, tgt_len):
            logits, hidden = self.decoder(dec_input, hidden)
            all_logits[:, t - 1] = logits

            # Teacher forcing: use real target token or model's prediction
            if random.random() < teacher_forcing_ratio:
                dec_input = tgt[:, t]
            else:
                dec_input = logits.argmax(dim=-1)

        return all_logits   # (B, T-1, V)


# --------------------------------------------------------------------------- #
# Factory                                                                      #
# --------------------------------------------------------------------------- #

def build_seq2seq(config, src_vocab_size, tgt_vocab_size, cell_type='lstm'):
    """Convenience factory that reads hyper-parameters from config."""
    encoder = Encoder(
        vocab_size  = src_vocab_size,
        embed_size  = config.RNN_EMBED_SIZE,
        hidden_size = config.RNN_HIDDEN_SIZE,
        num_layers  = config.RNN_NUM_LAYERS,
        dropout     = config.RNN_DROPOUT,
        cell_type   = cell_type,
    )
    decoder = Decoder(
        vocab_size  = tgt_vocab_size,
        embed_size  = config.RNN_EMBED_SIZE,
        hidden_size = config.RNN_HIDDEN_SIZE,
        num_layers  = config.RNN_NUM_LAYERS,
        dropout     = config.RNN_DROPOUT,
        cell_type   = cell_type,
    )
    model = Seq2Seq(encoder, decoder, config.DEVICE)
    return model
