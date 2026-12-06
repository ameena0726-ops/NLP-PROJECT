import json

from .config import (
    VOCAB_FILE,
    TOKENIZED_DATA_FILE,
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
    PAD_TOKEN,
    UNK_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
)


def load_vocabulary():
    """
    Load the original shared vocabulary.
    """

    with open(VOCAB_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    # Ensure vocabulary IDs are contiguous
    expected_ids = set(range(len(vocabulary)))

    if set(vocabulary.values()) != expected_ids:
        raise ValueError("Vocabulary IDs are not contiguous.")

    # Check required special tokens
    for token in [UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]:
        if token not in vocabulary:
            raise ValueError(
                f"Missing required token: {token}"
            )

    return vocabulary


def create_neural_vocabulary(vocabulary):
    """
    Add a padding token without modifying
    the original vocabulary or existing IDs.
    """

    neural_vocab = vocabulary.copy()

    if PAD_TOKEN not in neural_vocab:
        neural_vocab[PAD_TOKEN] = len(neural_vocab)

    return neural_vocab


def load_encoded_data():
    """
    Load the existing numerical sentence encodings.
    """

    with open(
        TOKENIZED_DATA_FILE, "r", encoding="utf-8"
    ) as file:
        data = json.load(file)

    required_splits = ["train", "validation", "test"]

    for split in required_splits:
        if split not in data:
            raise ValueError(f"Missing split: {split}")

    return data


def load_text_file(file_path):
    """
    Load cleaned sentences from a text file.
    """

    with open(file_path, "r", encoding="utf-8") as file:
        sentences = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return sentences


def load_text_data():
    """
    Load cleaned text for BERT experiments.
    """

    return {
        "train": load_text_file(TRAIN_FILE),
        "validation": load_text_file(VAL_FILE),
        "test": load_text_file(TEST_FILE),
    }


def validate_dataset(vocabulary, encoded_data, text_data):
    """
    Validate sentence counts, token IDs
    and sentence boundary markers.
    """

    valid_ids = set(vocabulary.values())

    sos_id = vocabulary[SOS_TOKEN]
    eos_id = vocabulary[EOS_TOKEN]

    statistics = {}

    for split in ["train", "validation", "test"]:

        encoded_sentences = encoded_data[split]
        text_sentences = text_data[split]

        if len(encoded_sentences) != len(text_sentences):
            raise ValueError(
                f"Sentence count mismatch in {split}"
            )

        for index, sentence in enumerate(encoded_sentences):

            if len(sentence) < 2:
                raise ValueError(
                    f"Invalid sentence in {split}: {index}"
                )

            if sentence[0] != sos_id:
                raise ValueError(
                    f"Missing SOS in {split}: {index}"
                )

            if sentence[-1] != eos_id:
                raise ValueError(
                    f"Missing EOS in {split}: {index}"
                )

            if any(
                token_id not in valid_ids
                for token_id in sentence
            ):
                raise ValueError(
                    f"Invalid token ID in {split}: {index}"
                )

        statistics[split] = {
            "sentences": len(encoded_sentences),

            "word_tokens": sum(
                len(sentence) - 2
                for sentence in encoded_sentences
            ),

            "prediction_targets": sum(
                len(sentence) - 1
                for sentence in encoded_sentences
            ),

            "max_sentence_length": max(
                map(len, encoded_sentences)
            ),
        }

    return statistics
