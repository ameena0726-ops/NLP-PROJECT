import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. Feedforward Neural Network (FFNN)
# ==========================================

class FFNNLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        hidden_dim=128,
        context_size=3,
        dropout=0.2,
        output_vocab_size=None,
        pad_id=None
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_size = context_size
        self.pad_id = pad_id

        self.output_vocab_size = (
            vocab_size
            if output_vocab_size is None
            else output_vocab_size
        )

        # Word embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )

        # Hidden layer
        self.fc1 = nn.Linear(
            context_size * embedding_dim,
            hidden_dim
        )

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Output layer excludes padding
        # when output_vocab_size is smaller
        self.fc2 = nn.Linear(
            hidden_dim,
            self.output_vocab_size
        )

    def forward(self, x):

        # Convert word IDs into embeddings
        x = self.embedding(x)

        # Concatenate context word embeddings
        x = x.reshape(x.size(0), -1)

        # Hidden layer and activation
        x = F.relu(self.fc1(x))

        # Apply dropout
        x = self.dropout(x)

        # Generate vocabulary logits
        logits = self.fc2(x)

        return logits

    def predict_proba(self, x):

        logits = self.forward(x)

        return F.softmax(logits, dim=-1)


# ==========================================
# 2. Recurrent Neural Network (RNN)
# ==========================================

class RNNLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        hidden_dim=128,
        num_layers=1,
        dropout=0.2,
        output_vocab_size=None,
        pad_id=None
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_id = pad_id

        self.output_vocab_size = (
            vocab_size
            if output_vocab_size is None
            else output_vocab_size
        )

        # Word embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )

        # Recurrent layer
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Output regularization
        self.dropout = nn.Dropout(dropout)

        # Vocabulary prediction layer
        self.fc = nn.Linear(
            hidden_dim,
            self.output_vocab_size
        )

    def forward(self, x, hidden=None):

        # Convert word IDs to embeddings
        embedded = self.embedding(x)

        # Process the sequence
        output, hidden = self.rnn(
            embedded,
            hidden
        )

        # Apply dropout
        output = self.dropout(output)

        # Predict next word at every timestep
        logits = self.fc(output)

        return logits, hidden

    def predict_proba(self, x, hidden=None):

        logits, hidden = self.forward(x, hidden)

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        return probabilities, hidden


# ==========================================
# 3. Long Short-Term Memory (LSTM)
# ==========================================

class LSTMLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        hidden_dim=128,
        num_layers=1,
        dropout=0.2,
        output_vocab_size=None,
        pad_id=None
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_id = pad_id

        self.output_vocab_size = (
            vocab_size
            if output_vocab_size is None
            else output_vocab_size
        )

        # Word embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )

        # LSTM recurrent layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Output regularization
        self.dropout = nn.Dropout(dropout)

        # Vocabulary prediction layer
        self.fc = nn.Linear(
            hidden_dim,
            self.output_vocab_size
        )

    def forward(self, x, hidden=None):

        # Convert word IDs to embeddings
        embedded = self.embedding(x)

        # Process sequence through LSTM
        output, hidden = self.lstm(
            embedded,
            hidden
        )

        # Apply dropout
        output = self.dropout(output)

        # Generate vocabulary logits
        logits = self.fc(output)

        return logits, hidden

    def predict_proba(self, x, hidden=None):

        logits, hidden = self.forward(x, hidden)

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        return probabilities, hidden