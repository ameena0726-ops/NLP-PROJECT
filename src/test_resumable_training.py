import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .neural_models import (
    FFNNLanguageModel,
    RNNLanguageModel,
    LSTMLanguageModel
)

from .neural_data import create_dataloader

from .resumable_training import (
    train_model_resumable
)


SEED = 42

DEVICE = torch.device("cpu")

torch.set_num_threads(2)

PAD_ID = 0

VOCAB_SIZE = 13


# ==========================================
# Small deterministic dataset
# ==========================================

train_sentences = [
    [2, 4, 5, 6, 7, 4, 8, 3],
    [2, 4, 9, 10, 11, 3],
    [2, 4, 5, 12, 3],
    [2, 4, 9, 12, 3]
]

val_sentences = [
    [2, 4, 5, 12, 3],
    [2, 4, 9, 10, 3]
]


# ==========================================
# Model configurations
# ==========================================

configurations = [
    (
        "ffnn",
        "ffnn",
        FFNNLanguageModel,
        {"context_size": 3}
    ),
    (
        "rnn",
        "rnn",
        RNNLanguageModel,
        {"num_layers": 1}
    ),
    (
        "lstm_1",
        "lstm",
        LSTMLanguageModel,
        {"num_layers": 1}
    ),
    (
        "lstm_2",
        "lstm",
        LSTMLanguageModel,
        {"num_layers": 2}
    )
]


def make_model(model_class, kwargs):

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    return model_class(
        vocab_size=VOCAB_SIZE,
        embedding_dim=16,
        hidden_dim=32,
        dropout=0.2,
        pad_id=PAD_ID,
        **kwargs
    )


def make_loaders(model_type):

    options = {}

    if model_type != "ffnn":

        options = {
            "length_bucket": True,
            "max_tokens": 16
        }

    train_loader = create_dataloader(
        sentences=train_sentences,
        model_type=model_type,
        batch_size=2,
        context_size=3,
        pad_id=PAD_ID,
        shuffle=True,
        seed=SEED,
        **options
    )

    val_loader = create_dataloader(
        sentences=val_sentences,
        model_type=model_type,
        batch_size=2,
        context_size=3,
        pad_id=PAD_ID,
        shuffle=False,
        seed=SEED,
        **options
    )

    return train_loader, val_loader


# ==========================================
# Compare uninterrupted and resumed runs
# ==========================================

def run_tests():

    with tempfile.TemporaryDirectory() as directory:

        checkpoint_dir = Path(directory)

        for name, model_type, model_class, kwargs in configurations:

            print("\n" + "=" * 60)

            print("TESTING:", name.upper())

            print("=" * 60)

            # ------------------------------
            # Uninterrupted training
            # ------------------------------

            model = make_model(
                model_class,
                kwargs
            )

            train_loader, val_loader = make_loaders(
                model_type
            )

            full_model, full_history, full_summary = (
                train_model_resumable(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    model_type=model_type,
                    device=DEVICE,
                    pad_id=PAD_ID,
                    checkpoint_dir=checkpoint_dir,
                    run_name=f"{name}_full",
                    learning_rate=0.01,
                    num_epochs=4,
                    patience=10,
                    seed=SEED
                )
            )

            # ------------------------------
            # Train only two epochs
            # ------------------------------

            model = make_model(
                model_class,
                kwargs
            )

            train_loader, val_loader = make_loaders(
                model_type
            )

            _, partial_history, partial_summary = (
                train_model_resumable(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    model_type=model_type,
                    device=DEVICE,
                    pad_id=PAD_ID,
                    checkpoint_dir=checkpoint_dir,
                    run_name=f"{name}_resumed",
                    learning_rate=0.01,
                    num_epochs=2,
                    patience=10,
                    seed=SEED
                )
            )

            assert partial_summary["epochs_completed"] == 2

            # ------------------------------
            # Simulate a new session
            # ------------------------------

            model = make_model(
                model_class,
                kwargs
            )

            train_loader, val_loader = make_loaders(
                model_type
            )

            resumed_model, resumed_history, resumed_summary = (
                train_model_resumable(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    model_type=model_type,
                    device=DEVICE,
                    pad_id=PAD_ID,
                    checkpoint_dir=checkpoint_dir,
                    run_name=f"{name}_resumed",
                    learning_rate=0.01,
                    num_epochs=4,
                    patience=10,
                    seed=SEED,
                    resume=True
                )
            )

            # ------------------------------
            # Verify training history
            # ------------------------------

            assert resumed_summary["epochs_completed"] == 4

            for key in full_history:

                if key == "epoch_time":
                    continue

                np.testing.assert_allclose(
                    full_history[key],
                    resumed_history[key],
                    rtol=1e-6,
                    atol=1e-7
                )

            # ------------------------------
            # Verify best model weights
            # ------------------------------

            for key, tensor in full_model.state_dict().items():

                torch.testing.assert_close(
                    tensor,
                    resumed_model.state_dict()[key],
                    rtol=1e-6,
                    atol=1e-7
                )

            # ------------------------------
            # Verify latest model weights
            # ------------------------------

            full_checkpoint = torch.load(
                checkpoint_dir / f"{name}_full_latest.pt",
                map_location="cpu",
                weights_only=True
            )

            resumed_checkpoint = torch.load(
                checkpoint_dir / f"{name}_resumed_latest.pt",
                map_location="cpu",
                weights_only=True
            )

            assert full_checkpoint["epoch"] == 4
            assert resumed_checkpoint["epoch"] == 4

            for key, tensor in (
                full_checkpoint["model_state_dict"].items()
            ):

                torch.testing.assert_close(
                    tensor,
                    resumed_checkpoint["model_state_dict"][key],
                    rtol=1e-6,
                    atol=1e-7
                )

            # ------------------------------
            # Verify best epoch
            # ------------------------------

            assert (
                full_summary["best_epoch"]
                == resumed_summary["best_epoch"]
            )

            assert (
                abs(
                    full_summary["best_val_loss"]
                    - resumed_summary["best_val_loss"]
                ) < 1e-6
            )

            assert torch.all(
                resumed_model.embedding.weight[PAD_ID] == 0
            ).item()

            print("\nTraining history: PASSED")
            print("Latest model weights: PASSED")
            print("Best model weights: PASSED")
            print("Best epoch: PASSED")
            print("Best validation loss: PASSED")
            print("Padding embedding: PASSED")

            print(
                f"\n{name.upper()} RESUME TEST PASSED!"
            )

    print("\n" + "=" * 60)

    print("ALL RESUMABLE TRAINING TESTS PASSED!")


if __name__ == "__main__":

    run_tests()