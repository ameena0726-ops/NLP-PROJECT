from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

# Processed dataset files
TRAIN_FILE = PROCESSED_DATA_DIR / "train.txt"
VAL_FILE = PROCESSED_DATA_DIR / "validation.txt"
TEST_FILE = PROCESSED_DATA_DIR / "test.txt"

VOCAB_FILE = PROCESSED_DATA_DIR / "vocabulary.json"
TOKENIZED_DATA_FILE = PROCESSED_DATA_DIR / "tokenized_data.json"
ABLATION_DATA_FILE = PROCESSED_DATA_DIR / "ablation_data.json"

# Dataset configuration
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"

SEED = 42

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Vocabulary configuration
MIN_FREQ = 2

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<UNK>"
SOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"

# Neural model configuration
EMBEDDING_DIM = 64
HIDDEN_DIM = 128
CONTEXT_SIZE = 3
DROPOUT = 0.2

# Training configuration
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
PATIENCE = 3
GRAD_CLIP = 1.0

# BERT configuration
BERT_MODEL_NAME = "distilbert-base-uncased"
BERT_MAX_LENGTH = 64
BERT_BATCH_SIZE = 8
BERT_LEARNING_RATE = 2e-5
BERT_EPOCHS = 3
MLM_PROBABILITY = 0.15