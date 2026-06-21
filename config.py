import os
import torch
import os

class Config:
    # General
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    RESULTS_DIR = os.path.join(BASE_DIR, 'results')

    # MLP Hyperparameters
    MLP_EPOCHS = 100
    MLP_BATCH_SIZE = 32
    MLP_LEARNING_RATE = 0.001
    MLP_HIDDEN_DIMS = [64, 32]
    
    # CNN Hyperparameters
    CNN_EPOCHS = 3

    # RNN / Seq2Seq Hyperparameters
    RNN_EPOCHS = 5
    RNN_BATCH_SIZE = 256
    RNN_LEARNING_RATE = 0.001
    RNN_HIDDEN_SIZE = 128
    RNN_EMBED_SIZE = 64
    RNN_NUM_LAYERS = 1
    RNN_DROPOUT = 0.3
    RNN_GRAD_CLIP = 1.0
    RNN_TEACHER_FORCING_RATIO = 0.5
    RNN_BEAM_WIDTH = 3

    # Data
    RNN_MAX_VOCAB = 5000
    RNN_MAX_SEQ_LEN = 12
    RNN_MAX_PAIRS = 1000   # cap for tractable CPU training
    RNN_DATA_URL = 'https://www.manythings.org/anki/fra-eng.zip'
    RNN_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fra.txt')
    CNN_BATCH_SIZE = 64
    CNN_LEARNING_RATE = 0.001
