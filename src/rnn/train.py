"""
Training and evaluation loop for Seq2Seq models.

Key features:
- Masked cross-entropy loss (ignores PAD tokens)
- Gradient clipping
- Configurable teacher forcing ratio
- Per-epoch perplexity logging
- Best-model checkpoint saving
"""
import os
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim

from src.utils.logger import setup_logger
from src.utils.metrics import plot_training_curves
from src.rnn.data import PAD_IDX


# --------------------------------------------------------------------------- #
# Loss                                                                         #
# --------------------------------------------------------------------------- #

class MaskedCELoss(nn.Module):
    """
    Cross-entropy that ignores PAD positions.
    Logits : (batch, seq_len, vocab)
    Targets: (batch, seq_len)
    """
    def __init__(self, pad_idx=PAD_IDX):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction='mean')

    def forward(self, logits, targets):
        # logits:  (B, T, V)  →  (B*T, V)
        # targets: (B, T)     →  (B*T,)
        B, T, V = logits.shape
        return self.criterion(logits.reshape(B * T, V), targets.reshape(B * T))


# --------------------------------------------------------------------------- #
# Perplexity                                                                   #
# --------------------------------------------------------------------------- #

def perplexity(loss):
    """Perplexity from average cross-entropy loss: PP = e^loss."""
    return math.exp(min(loss, 500))   # cap to avoid overflow


# --------------------------------------------------------------------------- #
# Train one epoch                                                              #
# --------------------------------------------------------------------------- #

def train_epoch(model, loader, optimizer, criterion, config):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    total_grad_norm = 0.0
    num_batches = 0

    for src, tgt, src_mask, tgt_mask in loader:
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)

        optimizer.zero_grad()

        # model receives full tgt and slices internally:
        # decoder input = tgt[:, :-1], target = tgt[:, 1:]
        logits = model(src, tgt,
                       teacher_forcing_ratio=config.RNN_TEACHER_FORCING_RATIO)
        # logits: (B, tgt_len-1, V) ; target: tgt[:, 1:]
        target_tokens = tgt[:, 1:]

        loss = criterion(logits, target_tokens)
        loss.backward()

        # Gradient clipping (CRITICAL for RNN stability)
        grad_clip_val = getattr(config, 'RNN_GRAD_CLIP', None)
        if grad_clip_val is not None and grad_clip_val > 0:
            norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip_val)
        else:
            norm = nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
            
        total_grad_norm += norm.item() if hasattr(norm, 'item') else float(norm)
        num_batches += 1
        
        optimizer.step()

        # Accumulate loss weighted by number of non-PAD target tokens
        n_tokens = (target_tokens != PAD_IDX).sum().item()
        total_loss   += loss.item() * n_tokens
        total_tokens += n_tokens

    epoch_loss = total_loss / max(total_tokens, 1)
    avg_grad_norm = total_grad_norm / max(num_batches, 1)
    return epoch_loss, avg_grad_norm


# --------------------------------------------------------------------------- #
# Evaluate one epoch                                                           #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def eval_epoch(model, loader, criterion, config):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for src, tgt, src_mask, tgt_mask in loader:
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)

        logits = model(src, tgt, teacher_forcing_ratio=0.0)
        target_tokens = tgt[:, 1:]

        loss = criterion(logits, target_tokens)
        n_tokens = (target_tokens != PAD_IDX).sum().item()
        total_loss   += loss.item() * n_tokens
        total_tokens += n_tokens

    return total_loss / max(total_tokens, 1)


# --------------------------------------------------------------------------- #
# Full training loop                                                           #
# --------------------------------------------------------------------------- #

def train_seq2seq(model, train_loader, val_loader, config, experiment_name):
    log_file = os.path.join(config.RESULTS_DIR, f'rnn_{experiment_name}.log')
    logger = setup_logger(f'rnn_{experiment_name}', log_file)

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    checkpoint_path = os.path.join(config.MODELS_DIR,
                                   f'rnn_{experiment_name}_best.pth')

    optimizer = optim.Adam(model.parameters(), lr=config.RNN_LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    criterion = MaskedCELoss()

    train_losses, val_losses, grad_norms = [], [], []
    best_val_loss = float('inf')

    logger.info(f"Training '{experiment_name}' on {config.DEVICE}  "
                f"| params: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, config.RNN_EPOCHS + 1):
        t0 = time.time()
        train_loss, avg_grad_norm = train_epoch(model, train_loader, optimizer, criterion, config)
        val_loss   = eval_epoch(model, val_loader,   criterion, config)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        grad_norms.append(avg_grad_norm)

        logger.info(
            f"Epoch {epoch:02d}/{config.RNN_EPOCHS} | "
            f"Train Loss: {train_loss:.4f}  PP: {perplexity(train_loss):8.2f} | "
            f"Val Loss: {val_loss:.4f}  PP: {perplexity(val_loss):8.2f} | "
            f"Grad Norm: {avg_grad_norm:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
            f"Elapsed: {time.time()-t0:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

    logger.info(f"Best Val Loss: {best_val_loss:.4f}  "
                f"Best PP: {perplexity(best_val_loss):.2f}")

    # Save training curves
    plot_training_curves(
        train_losses, val_losses,
        title=f'Seq2Seq Training Curves ({experiment_name})',
        save_path=os.path.join(config.RESULTS_DIR,
                               f'rnn_curves_{experiment_name}.png')
    )

    return train_losses, val_losses, best_val_loss, grad_norms
