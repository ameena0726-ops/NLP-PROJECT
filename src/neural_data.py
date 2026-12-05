import torch

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from functools import partial


# ==========================================
# FFNN Dataset
# ==========================================

class FFNNDataset(Dataset):

    def __init__(
        self,
        sentences,
        context_size=3,
        pad_id=0
    ):
        self.sentences = sentences
        self.context_size = context_size
        self.pad_id = pad_id

        self.examples = []

        for sentence_idx, sentence in enumerate(sentences):

            # Skip sentences without a prediction target
            if len(sentence) < 2:
                continue

            # Predict every token after <s>
            for target_idx in range(1, len(sentence)):

                self.examples.append(
                    (sentence_idx, target_idx)
                )

    def __len__(self):

        return len(self.examples)

    def __getitem__(self, idx):

        sentence_idx, target_idx = self.examples[idx]

        sentence = self.sentences[sentence_idx]

        # Extract previous context words
        start_idx = max(
            0,
            target_idx - self.context_size
        )

        context = list(
            sentence[start_idx:target_idx]
        )

        # Left-pad short contexts
        padding_needed = (
            self.context_size - len(context)
        )

        context = (
            [self.pad_id] * padding_needed
            + context
        )

        target = sentence[target_idx]

        return (
            torch.tensor(context, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )
    # ==========================================
# Recurrent Dataset — RNN and LSTM
# ==========================================

class SequenceDataset(Dataset):

    def __init__(self, sentences):

        self.sentences = [
            sentence
            for sentence in sentences
            if len(sentence) >= 2
        ]

    def __len__(self):

        return len(self.sentences)

    def __getitem__(self, idx):

        sentence = self.sentences[idx]

        # All tokens except the last token
        inputs = sentence[:-1]

        # All tokens except the first token
        targets = sentence[1:]

        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long)
        )
    # ==========================================
# Padding function for recurrent models
# ==========================================

def sequence_collate_fn(batch, pad_id=0):

    inputs, targets = zip(*batch)

    padded_inputs = pad_sequence(
        inputs,
        batch_first=True,
        padding_value=pad_id
    )

    padded_targets = pad_sequence(
        targets,
        batch_first=True,
        padding_value=pad_id
    )

    return padded_inputs, padded_targets
# ==========================================
# DataLoader factory
# ==========================================

def create_dataloader(
    sentences,
    model_type,
    batch_size=16,
    context_size=3,
    pad_id=0,
    shuffle=False,
    seed=42
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    if model_type == "ffnn":

        dataset = FFNNDataset(
            sentences=sentences,
            context_size=context_size,
            pad_id=pad_id
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            num_workers=0
        )

    elif model_type in ["rnn", "lstm"]:

        dataset = SequenceDataset(
            sentences=sentences
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            collate_fn=partial(
                sequence_collate_fn,
                pad_id=pad_id
            ),
            num_workers=0
        )

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )