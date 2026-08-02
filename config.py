"""
config.py

Central configuration file for the Mini Transformer Decoder Model.
All configurable hyperparameters are defined here.
"""

# Model Configuration
VOCAB_SIZE = 1000
EMBED_DIM = 256
NUM_HEADS = 4
FF_HIDDEN_DIM = 512
NUM_LAYERS = 4
MAX_SEQ_LEN = 512
DROPOUT = 0.1