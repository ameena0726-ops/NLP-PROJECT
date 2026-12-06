import torch
import random

from bisect import bisect_right
from functools import partial

from torch.utils.data import (
    Dataset,
    DataLoader,
    Sampler
)

from torch.nn.utils.rnn import pad_sequence


# ==========================================
# 1. Optimized FFNN Dataset
# ==========================================

class FFNNDataset(Dataset):

    def __init__(
        self,
        sentences,
        context_size=3,
        pad_id=0
    ):

        if context_size < 1:
            raise ValueError(
                "context_size must be at least 1."
            )

        self.sentences = [
            sentence
            for sentence in sentences
            if len(sentence) >= 2
        ]

        self.context_size = context_size
        self.pad_id = pad_id

        # Cumulative prediction-target offsets
        self.offsets = [0]

        for sentence in self.sentences:

            num_targets = len(sentence) - 1

            self.offsets.append(
                self.offsets[-1] + num_targets
            )

        self.total_examples = self.offsets[-1]

    def __len__(self):

        return self.total_examples

    def __getitem__(self, idx):

        # Support negative indexing
        if idx < 0:
            idx += self.total_examples

        if idx < 0 or idx >= self.total_examples:
            raise IndexError(
                "FFNN dataset index out of range."
            )

        # Locate the sentence using binary search
        sentence_idx = (
            bisect_right(self.offsets, idx) - 1
        )

        # Locate the target inside that sentence
        target_idx = (
            idx - self.offsets[sentence_idx] + 1
        )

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
            torch.tensor(
                context,
                dtype=torch.long
            ),

            torch.tensor(
                target,
                dtype=torch.long
            )
        )


# ==========================================
# 2. Recurrent Dataset — RNN and LSTM
# ==========================================

class SequenceDataset(Dataset):

    def __init__(self, sentences):

        self.sentences = [
            sentence
            for sentence in sentences
            if len(sentence) >= 2
        ]

        # Number of prediction targets per sentence
        self.lengths = [
            len(sentence) - 1
            for sentence in self.sentences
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
            torch.tensor(
                inputs,
                dtype=torch.long
            ),

            torch.tensor(
                targets,
                dtype=torch.long
            )
        )


# ==========================================
# 3. Padding function for recurrent models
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
# 4. Length-aware batch sampler
# ==========================================

class LengthBucketBatchSampler(Sampler):

    def __init__(
        self,
        lengths,
        batch_size=16,
        shuffle=True,
        seed=42,
        bucket_size_multiplier=20,
        max_tokens=None
    ):

        if batch_size < 1:
            raise ValueError(
                "batch_size must be at least 1."
            )

        if bucket_size_multiplier < 1:
            raise ValueError(
                "bucket_size_multiplier must be at least 1."
            )

        if max_tokens is not None and max_tokens < 1:
            raise ValueError(
                "max_tokens must be positive."
            )

        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.max_tokens = max_tokens

        self.bucket_size = (
            batch_size * bucket_size_multiplier
        )

        self.epoch = 0

    def set_epoch(self, epoch):

        self.epoch = epoch

    def _create_batches(self):

        rng = random.Random(
            self.seed + self.epoch
        )

        indices = list(
            range(len(self.lengths))
        )

        # Randomize sentence order before bucketing
        if self.shuffle:

            rng.shuffle(indices)

        batches = []

        # Process manageable groups of sentences
        for start in range(
            0,
            len(indices),
            self.bucket_size
        ):

            bucket = indices[
                start:start + self.bucket_size
            ]

            # Group sentences with similar lengths
            bucket.sort(
                key=lambda idx: self.lengths[idx]
            )

            current_batch = []
            current_max_length = 0

            for idx in bucket:

                sentence_length = self.lengths[idx]

                proposed_max_length = max(
                    current_max_length,
                    sentence_length
                )

                proposed_batch_size = (
                    len(current_batch) + 1
                )

                # Estimate padded token positions
                proposed_tokens = (
                    proposed_max_length
                    * proposed_batch_size
                )

                exceeds_batch_size = (
                    proposed_batch_size
                    > self.batch_size
                )

                exceeds_token_budget = (
                    self.max_tokens is not None
                    and proposed_tokens > self.max_tokens
                )

                # Finalize the existing batch
                if current_batch and (
                    exceeds_batch_size
                    or exceeds_token_budget
                ):

                    batches.append(current_batch)

                    current_batch = []
                    current_max_length = 0

                current_batch.append(idx)

                current_max_length = max(
                    current_max_length,
                    sentence_length
                )

            # Keep the final incomplete batch
            if current_batch:

                batches.append(current_batch)

        # Randomize batch order during training
        if self.shuffle:

            rng.shuffle(batches)

        return batches

    def __iter__(self):

        batches = self._create_batches()

        # Change the random ordering next epoch
        if self.shuffle:

            self.epoch += 1

        return iter(batches)

    def __len__(self):

        return len(
            self._create_batches()
        )


# ==========================================
# 5. DataLoader factory
# ==========================================

def create_dataloader(
    sentences,
    model_type,
    batch_size=16,
    context_size=3,
    pad_id=0,
    shuffle=False,
    seed=42,
    length_bucket=False,
    bucket_size_multiplier=20,
    max_tokens=None
):

    if batch_size < 1:

        raise ValueError(
            "batch_size must be at least 1."
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    # ======================================
    # FFNN DataLoader
    # ======================================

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

    # ======================================
    # RNN and LSTM DataLoader
    # ======================================

    elif model_type in ["rnn", "lstm"]:

        dataset = SequenceDataset(
            sentences=sentences
        )

        collate_function = partial(
            sequence_collate_fn,
            pad_id=pad_id
        )

        # Optional memory-efficient batching
        if length_bucket or max_tokens is not None:

            batch_sampler = LengthBucketBatchSampler(
                lengths=dataset.lengths,
                batch_size=batch_size,
                shuffle=shuffle,
                seed=seed,
                bucket_size_multiplier=(
                    bucket_size_multiplier
                ),
                max_tokens=max_tokens
            )

            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                collate_fn=collate_function,
                generator=generator,
                num_workers=0
            )

        # Standard batching for backward compatibility
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            collate_fn=collate_function,
            num_workers=0
        )

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )