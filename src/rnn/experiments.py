"""
Experiment runner for Part III: Sequence Models.

Runs three controlled experiments (RNN / LSTM / GRU) under identical
training conditions, then evaluates with:
  - Perplexity (on test set)
  - BLEU score  (greedy + beam search on 200 test sentences)
  - Qualitative sample predictions

Results are saved to results/ and models/ directories.
"""
import os
import sys
import json
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config
from src.rnn.data import get_translation_dataloaders, EOS_IDX, SOS_IDX
from src.rnn.models import build_seq2seq
from src.rnn.train import train_seq2seq, eval_epoch, MaskedCELoss, perplexity
from src.rnn.decoding import greedy_decode, beam_search_decode, corpus_bleu
from src.utils.logger import setup_logger
import matplotlib.pyplot as plt
import matplotlib


# --------------------------------------------------------------------------- #
# Qualitative evaluation                                                       #
# --------------------------------------------------------------------------- #

def evaluate_qualitative(model, test_loader, src_vocab, tgt_vocab,
                          config, experiment_name, n_samples=10):
    """Translate n_samples sentences and save them to a text file."""
    logger = __import__('logging').getLogger(f'rnn_{experiment_name}')
    model.eval()

    # Load best checkpoint
    ckpt = os.path.join(config.MODELS_DIR, f'rnn_{experiment_name}_best.pth')
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=config.DEVICE))

    lines = [f"=== Sample Predictions ({experiment_name}) ===\n"]
    greedy_refs, greedy_hyps = [], []
    beam_hyps = []

    count = 0
    for src_batch, tgt_batch, _, _ in test_loader:
        for i in range(src_batch.size(0)):
            if count >= n_samples:
                break

            # Source sentence (strip PAD)
            src_ids = [t.item() for t in src_batch[i]
                       if t.item() not in (0,)]
            tgt_ids = [t.item() for t in tgt_batch[i]
                       if t.item() not in (0, SOS_IDX)]
            # Strip EOS from reference
            ref = [tgt_vocab.idx2token.get(t, '<UNK>') for t in tgt_ids
                   if t != EOS_IDX]

            src_words = src_vocab.denumericalize(src_ids[:-1])  # drop <EOS>

            greedy = greedy_decode(model, src_ids, tgt_vocab,
                                   device=config.DEVICE)
            beam   = beam_search_decode(model, src_ids, tgt_vocab,
                                        beam_width=config.RNN_BEAM_WIDTH,
                                        device=config.DEVICE)

            greedy_refs.append(ref)
            greedy_hyps.append(greedy)
            beam_hyps.append(beam)

            lines.append(f"[{count+1}]")
            lines.append(f"  SRC    : {' '.join(src_words)}")
            lines.append(f"  REF    : {' '.join(ref)}")
            lines.append(f"  GREEDY : {' '.join(greedy)}")
            lines.append(f"  BEAM   : {' '.join(beam)}")
            lines.append("")
            count += 1

        if count >= n_samples:
            break

    bleu_greedy = corpus_bleu(greedy_refs, greedy_hyps) * 100
    bleu_beam   = corpus_bleu(greedy_refs, beam_hyps)   * 100
    lines.append(f"BLEU (Greedy): {bleu_greedy:.2f}")
    lines.append(f"BLEU (Beam)  : {bleu_beam:.2f}")

    pred_file = os.path.join(config.RESULTS_DIR,
                             f'rnn_predictions_{experiment_name}.txt')
    with open(pred_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    logger.info(f"BLEU (Greedy): {bleu_greedy:.2f} | BLEU (Beam): {bleu_beam:.2f}")
    return bleu_greedy, bleu_beam


# --------------------------------------------------------------------------- #
# Comparison plot                                                              #
# --------------------------------------------------------------------------- #

def plot_comparison(all_results, config):
    """Plot training curves of all three models on a single figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, res in all_results.items():
        axes[0].plot(res['train_losses'], label=name)
        axes[1].plot(res['val_losses'],   label=name)

    axes[0].set_title('Train Loss (Cross-Entropy)')
    axes[1].set_title('Validation Loss (Cross-Entropy)')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()

    plt.suptitle('RNN vs LSTM vs GRU — Loss Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'rnn_comparison.png'))
    plt.close()


# --------------------------------------------------------------------------- #
# Main runner                                                                  #
# --------------------------------------------------------------------------- #

def run_rnn_experiments():
    config = Config()
    print("DEBUG: RNN_EPOCHS in run_rnn_experiments =", config.RNN_EPOCHS)
    print("DEBUG: RNN_MAX_PAIRS in run_rnn_experiments =", config.RNN_MAX_PAIRS)
    torch.manual_seed(config.SEED)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR,  exist_ok=True)

    print("Loading and preprocessing Fra-Eng data …")
    train_loader, val_loader, test_loader, src_vocab, tgt_vocab = \
        get_translation_dataloaders(config, seed=config.SEED)

    criterion = MaskedCELoss()
    cell_types = ['rnn', 'lstm', 'gru']
    all_results = {}

    for cell in cell_types:
        print(f"\n{'='*60}")
        print(f"  Training Seq2Seq with cell_type = {cell.upper()}")
        print(f"{'='*60}")

        model = build_seq2seq(config, len(src_vocab), len(tgt_vocab),
                              cell_type=cell)
        model.to(config.DEVICE)

        train_losses, val_losses, best_val_loss, grad_norms = train_seq2seq(
            model, train_loader, val_loader, config, experiment_name=cell
        )

        # Test perplexity
        model.load_state_dict(torch.load(
            os.path.join(config.MODELS_DIR, f'rnn_{cell}_best.pth'),
            map_location=config.DEVICE))
        test_loss = eval_epoch(model, test_loader, criterion, config)
        test_pp   = perplexity(test_loss)

        print(f"Test Perplexity ({cell.upper()}): {test_pp:.2f}")

        bleu_g, bleu_b = evaluate_qualitative(
            model, test_loader, src_vocab, tgt_vocab, config, cell
        )

        all_results[cell.upper()] = {
            'train_losses'   : train_losses,
            'val_losses'     : val_losses,
            'best_val_loss'  : best_val_loss,
            'test_perplexity': test_pp,
            'bleu_greedy'    : bleu_g,
            'bleu_beam'      : bleu_b,
            'grad_norms'     : grad_norms,
        }

    # ----------------------------------------------------------------------- #
    # Gradient Clipping Experiment (Part III - Requirement 5)                  #
    # ----------------------------------------------------------------------- #
    print(f"\n{'='*60}")
    print("  Running comparative experiment: RNN WITHOUT gradient clipping")
    print(f"{'='*60}")
    
    # Temporarily disable gradient clipping in config
    orig_clip = getattr(config, 'RNN_GRAD_CLIP', 1.0)
    config.RNN_GRAD_CLIP = None
    
    model_noclip = build_seq2seq(config, len(src_vocab), len(tgt_vocab), cell_type='rnn')
    model_noclip.to(config.DEVICE)
    
    noclip_train_losses, noclip_val_losses, noclip_best_val_loss, noclip_grad_norms = train_seq2seq(
        model_noclip, train_loader, val_loader, config, experiment_name='rnn_noclip'
    )
    
    # Restore original clipping value
    config.RNN_GRAD_CLIP = orig_clip
    
    # Plot gradient clipping comparison: Loss and Gradient Norms
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    baseline_train_losses = all_results['RNN']['train_losses']
    baseline_grad_norms = all_results['RNN']['grad_norms']
    
    # Subplot 1: Train Loss comparison
    axes[0].plot(baseline_train_losses, label='RNN (With Clipping, max=1.0)', color='blue')
    axes[0].plot(noclip_train_losses, label='RNN (Without Clipping)', color='red', linestyle='--')
    axes[0].set_title('Training Loss Comparison')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    # Subplot 2: Gradient Norms comparison
    axes[1].plot(baseline_grad_norms, label='RNN (With Clipping, max=1.0)', color='blue')
    axes[1].plot(noclip_grad_norms, label='RNN (Without Clipping)', color='red', linestyle='--')
    axes[1].set_title('Average Gradient Norm Comparison')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Norm')
    axes[1].legend()
    
    plt.suptitle('RNN Gradient Clipping Effect Study')
    plt.tight_layout()
    clip_comp_path = os.path.join(config.RESULTS_DIR, 'rnn_gradient_clipping_comparison.png')
    plt.savefig(clip_comp_path)
    plt.close()
    
    print(f"Gradient clipping comparison plot saved to: {clip_comp_path}")

    # Save numeric summary
    summary_path = os.path.join(config.RESULTS_DIR, 'rnn_comparison_summary.json')
    serializable = {k: {kk: vv if not isinstance(vv, list) else vv
                        for kk, vv in v.items()}
                    for k, v in all_results.items()}
    with open(summary_path, 'w') as f:
        json.dump(serializable, f, indent=2)

    plot_comparison(all_results, config)

    # Print summary table
    print("\n" + "="*65)
    print(f"{'Model':<8} {'Best Val Loss':>14} {'Test PP':>10} "
          f"{'BLEU Greedy':>12} {'BLEU Beam':>10}")
    print("-"*65)
    for name, res in all_results.items():
        print(f"{name:<8} {res['best_val_loss']:>14.4f} {res['test_perplexity']:>10.2f} "
              f"{res['bleu_greedy']:>12.2f} {res['bleu_beam']:>10.2f}")
    print("="*65)


if __name__ == "__main__":
    run_rnn_experiments()
