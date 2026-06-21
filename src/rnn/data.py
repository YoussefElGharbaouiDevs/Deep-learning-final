"""
Data pipeline for English-to-French (Fra-Eng) translation.
Covers: downloading, cleaning, tokenization, vocabulary building,
numericalization, padding, and DataLoader creation.
"""
import os
import re
import random
import zipfile
import unicodedata
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

# --------------------------------------------------------------------------- #
# Special tokens                                                               #
# --------------------------------------------------------------------------- #
PAD_TOKEN = '<PAD>'
SOS_TOKEN = '<SOS>'
EOS_TOKEN = '<EOS>'
UNK_TOKEN = '<UNK>'

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


class Vocabulary:
    """Maps tokens ↔ integer indices. Always reserves 4 special tokens."""

    def __init__(self, name):
        self.name = name
        self.token2idx = {PAD_TOKEN: PAD_IDX, SOS_TOKEN: SOS_IDX,
                          EOS_TOKEN: EOS_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        self.freq = Counter()

    def add_sentence(self, tokens):
        self.freq.update(tokens)

    def build(self, max_vocab: int):
        """Keep only the most frequent *max_vocab* tokens (plus specials)."""
        for token, _ in self.freq.most_common(max_vocab - 4):
            idx = len(self.token2idx)
            if token not in self.token2idx:
                self.token2idx[token] = idx
                self.idx2token[idx] = token

    def numericalize(self, tokens):
        return [self.token2idx.get(t, UNK_IDX) for t in tokens]

    def denumericalize(self, indices):
        return [self.idx2token.get(i, UNK_TOKEN) for i in indices]

    def __len__(self):
        return len(self.token2idx)


# --------------------------------------------------------------------------- #
# Text helpers                                                                 #
# --------------------------------------------------------------------------- #

def unicode_to_ascii(s):
    """Fold accented characters into plain ASCII."""
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )

def normalize_string(s):
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r'([.!?])', r' \1', s)           # space before punctuation
    s = re.sub(r'[^a-zA-Z.!?]+', r' ', s)       # keep only letters + punc
    s = re.sub(r'\s+', r' ', s).strip()
    return s

def tokenize(s):
    return s.split()


# --------------------------------------------------------------------------- #
# Download & load raw data                                                     #
# --------------------------------------------------------------------------- #

def download_fra_eng(data_dir):
    """Download the Tatoeba fra-eng zip if not already present."""
    zip_path = os.path.join(data_dir, 'fra-eng.zip')
    txt_path = os.path.join(data_dir, 'fra.txt')

    if os.path.exists(txt_path):
        return txt_path

    os.makedirs(data_dir, exist_ok=True)

    # If a zip was manually placed in data_dir, just extract it
    if os.path.exists(zip_path):
        print("Found existing fra-eng.zip — extracting …")
    else:
        url = 'https://www.manythings.org/anki/fra-eng.zip'
        print(f"Downloading Fra-Eng dataset from {url} …")
        req = urllib.request.Request(url, headers={
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/124.0.0.0 Safari/537.36'
            )
        })
        with urllib.request.urlopen(req) as response, \
             open(zip_path, 'wb') as out_f:
            out_f.write(response.read())
        print("Download complete.")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(data_dir)

    if os.path.exists(zip_path):
        os.remove(zip_path)

    return txt_path



def load_pairs(data_file, max_len, reverse=False):
    """
    Parse fra.txt and return (eng, fra) pairs with length ≤ max_len tokens.
    Optionally reverse the direction to get fra→eng.
    """
    pairs = []
    with open(data_file, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            eng = normalize_string(parts[0])
            fra = normalize_string(parts[1])
            eng_tok = tokenize(eng)
            fra_tok = tokenize(fra)
            if len(eng_tok) <= max_len and len(fra_tok) <= max_len:
                if reverse:
                    pairs.append((fra_tok, eng_tok))
                else:
                    pairs.append((eng_tok, fra_tok))

    random.shuffle(pairs)
    return pairs


# --------------------------------------------------------------------------- #
# Dataset                                                                      #
# --------------------------------------------------------------------------- #

class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_tokens, tgt_tokens = self.pairs[idx]
        # Numericalize: add <EOS> at the end
        src_ids = self.src_vocab.numericalize(src_tokens) + [EOS_IDX]
        tgt_ids = [SOS_IDX] + self.tgt_vocab.numericalize(tgt_tokens) + [EOS_IDX]
        return torch.tensor(src_ids, dtype=torch.long), \
               torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch):
    """Pad variable-length sequences and build attention masks."""
    src_seqs, tgt_seqs = zip(*batch)
    src_padded = pad_sequence(src_seqs, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_seqs, batch_first=True, padding_value=PAD_IDX)
    src_mask = (src_padded != PAD_IDX)   # True where real tokens exist
    tgt_mask = (tgt_padded != PAD_IDX)
    return src_padded, tgt_padded, src_mask, tgt_mask


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #

def get_translation_dataloaders(config, val_frac=0.1, test_frac=0.1, seed=42):
    """
    Downloads the dataset if needed, builds vocabularies, and returns
    (train_loader, val_loader, test_loader, src_vocab, tgt_vocab).
    """
    random.seed(seed)
    torch.manual_seed(seed)

    data_file = download_fra_eng(config.DATA_DIR)
    pairs = load_pairs(data_file, max_len=config.RNN_MAX_SEQ_LEN)

    # Cap dataset for tractable CPU training (full dataset preserved on disk)
    max_pairs = getattr(config, 'RNN_MAX_PAIRS', len(pairs))
    if max_pairs < len(pairs):
        pairs = pairs[:max_pairs]
        print(f"Dataset capped at {max_pairs} pairs (set Config.RNN_MAX_PAIRS=None for full dataset)")

    n = len(pairs)
    n_test = int(n * test_frac)
    n_val  = int(n * val_frac)
    n_train = n - n_val - n_test

    train_pairs = pairs[:n_train]
    val_pairs   = pairs[n_train:n_train + n_val]
    test_pairs  = pairs[n_train + n_val:]

    print(f"Dataset sizes — Train: {n_train}, Val: {n_val}, Test: {n_test}")

    # Build vocabularies on training data only
    src_vocab = Vocabulary('english')
    tgt_vocab = Vocabulary('french')
    for src_tok, tgt_tok in train_pairs:
        src_vocab.add_sentence(src_tok)
        tgt_vocab.add_sentence(tgt_tok)

    src_vocab.build(config.RNN_MAX_VOCAB)
    tgt_vocab.build(config.RNN_MAX_VOCAB)
    print(f"Vocab sizes — EN: {len(src_vocab)}, FR: {len(tgt_vocab)}")

    def make_loader(pairs, shuffle):
        ds = TranslationDataset(pairs, src_vocab, tgt_vocab)
        return DataLoader(ds, batch_size=config.RNN_BATCH_SIZE,
                          shuffle=shuffle, collate_fn=collate_fn)

    return (make_loader(train_pairs, shuffle=True),
            make_loader(val_pairs, shuffle=False),
            make_loader(test_pairs, shuffle=False),
            src_vocab, tgt_vocab)
