"""
Decoding strategies for Seq2Seq models.

Implements:
  1. Greedy decoding  — picks the most likely token at each step.
  2. Beam search      — maintains beam_width hypotheses and returns the best.

Both functions return readable text by mapping indices back to tokens.
"""
import torch
import torch.nn.functional as F
from src.rnn.data import SOS_IDX, EOS_IDX, PAD_IDX


# --------------------------------------------------------------------------- #
# Greedy Decoding                                                              #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def greedy_decode(model, src_sentence_ids, tgt_vocab, max_len=30, device='cpu'):
    """
    Decode a single source sentence (list of ints) with greedy search.

    Returns a list of target token strings (without <SOS>/<EOS>).
    """
    model.eval()
    src = torch.tensor(src_sentence_ids, dtype=torch.long).unsqueeze(0).to(device)

    _, hidden = model.encoder(src)

    dec_input = torch.tensor([SOS_IDX], device=device)
    decoded_tokens = []

    for _ in range(max_len):
        logits, hidden = model.decoder(dec_input, hidden)
        top_token = logits.argmax(dim=-1)         # (1,)

        token_id = top_token.item()
        if token_id == EOS_IDX:
            break
        decoded_tokens.append(token_id)
        dec_input = top_token

    return tgt_vocab.denumericalize(decoded_tokens)


# --------------------------------------------------------------------------- #
# Beam Search                                                                  #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def beam_search_decode(model, src_sentence_ids, tgt_vocab,
                       beam_width=3, max_len=30, device='cpu'):
    """
    Decode a single source sentence with beam search.

    Each beam is stored as (log_prob, token_ids, hidden_state).
    Returns the best decoded list of token strings.
    """
    model.eval()
    src = torch.tensor(src_sentence_ids, dtype=torch.long).unsqueeze(0).to(device)

    _, hidden = model.encoder(src)

    # Initialize beams: (cumulative_log_prob, token_id_list, hidden)
    initial_input = torch.tensor([SOS_IDX], device=device)
    logits, hidden = model.decoder(initial_input, hidden)
    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)    # (vocab,)

    # Start with top beam_width tokens
    top_log_probs, top_tokens = log_probs.topk(beam_width)
    beams = [
        (top_log_probs[i].item(), [top_tokens[i].item()], hidden)
        for i in range(beam_width)
    ]

    completed = []

    for _ in range(max_len - 1):
        new_beams = []
        for log_p, token_ids, h in beams:
            if token_ids[-1] == EOS_IDX:
                completed.append((log_p, token_ids))
                continue

            dec_input = torch.tensor([token_ids[-1]], device=device)
            logits, new_h = model.decoder(dec_input, h)
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            top_log_probs, top_tokens = log_probs.topk(beam_width)
            for i in range(beam_width):
                new_lp = log_p + top_log_probs[i].item()
                new_ids = token_ids + [top_tokens[i].item()]
                new_beams.append((new_lp, new_ids, new_h))

        # Prune: keep the beam_width most probable hypotheses
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_width]

        if not beams:
            break

    # Collect any unfinished beams
    for log_p, token_ids, _ in beams:
        completed.append((log_p, token_ids))

    if not completed:
        return []

    best_log_p, best_ids = max(completed, key=lambda x: x[0])

    # Strip <SOS> and <EOS>
    clean_ids = [t for t in best_ids if t not in (SOS_IDX, EOS_IDX)]
    return tgt_vocab.denumericalize(clean_ids)


# --------------------------------------------------------------------------- #
# BLEU Score (corpus-level, no external library required)                     #
# --------------------------------------------------------------------------- #

from collections import Counter
import math

def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

def sentence_bleu(reference, hypothesis, max_n=4):
    """Compute sentence-level BLEU-1..4 (no brevity penalty for simplicity)."""
    if not hypothesis:
        return 0.0
    bp = min(1.0, math.exp(1 - len(reference) / max(len(hypothesis), 1)))
    scores = []
    for n in range(1, max_n + 1):
        ref_ng  = _ngrams(reference,  n)
        hyp_ng  = _ngrams(hypothesis, n)
        clipped = sum(min(c, ref_ng[ng]) for ng, c in hyp_ng.items())
        denom   = max(len(hypothesis) - n + 1, 1)
        precision = clipped / denom
        scores.append(precision if precision > 0 else 1e-10)
    log_avg = sum(math.log(s) for s in scores) / max_n
    return bp * math.exp(log_avg)

def corpus_bleu(references, hypotheses, max_n=4):
    """Average sentence BLEU over the full corpus."""
    if not references:
        return 0.0
    return sum(sentence_bleu(r, h, max_n) for r, h in
               zip(references, hypotheses)) / len(references)
