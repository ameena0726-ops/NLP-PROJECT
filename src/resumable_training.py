import math
import os
import random
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.optim import Adam

from .neural_training import (
    train_one_epoch,
    evaluate_model,
    calculate_perplexity,
    count_parameters
)


# ==========================================
# Reproducible epoch initialization
# ==========================================

def set_epoch_seed(seed, epoch, train_loader, val_loader):

    epoch_seed = seed + epoch

    random.seed(epoch_seed)
    np.random.seed(epoch_seed)

    torch.manual_seed(epoch_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(epoch_seed)

    for loader in [train_loader, val_loader]:

        generator = getattr(loader, "generator", None)

        if generator is not None:
            generator.manual_seed(epoch_seed)

        sampler = getattr(loader, "sampler", None)

        sampler_generator = getattr(
            sampler, "generator", None
        )

        if sampler_generator is not None:
            sampler_generator.manual_seed(epoch_seed)

        batch_sampler = getattr(
            loader, "batch_sampler", None
        )

        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch - 1)


# ==========================================
# Safer checkpoint saving
# ==========================================

def atomic_save(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    with open(temporary_path, "wb") as file:

        torch.save(data, file)

        file.flush()

        os.fsync(file.fileno())

    os.replace(temporary_path, path)


# ==========================================
# Dataset fingerprint
# ==========================================

def dataset_fingerprint(loader):

    digest = hashlib.sha256()

    sentences = loader.dataset.sentences

    for sentence in sentences:

        encoded_sentence = np.asarray(
            sentence,
            dtype="<i4"
        )

        digest.update(
            len(sentence).to_bytes(8, "little")
        )

        digest.update(
            encoded_sentence.tobytes()
        )

    return digest.hexdigest()


# ==========================================
# Data loader configuration
# ==========================================

def loader_configuration(loader):

    batch_sampler = loader.batch_sampler

    return {
        "dataset_class": type(
            loader.dataset
        ).__name__,

        "dataset_size": len(loader.dataset),

        "batch_size": getattr(
            batch_sampler,
            "batch_size",
            loader.batch_size
        ),

        "max_tokens": getattr(
            batch_sampler,
            "max_tokens",
            None
        ),

        "bucket_size": getattr(
            batch_sampler,
            "bucket_size",
            None
        ),

        "sampler_class": type(
            loader.sampler
        ).__name__,

        "batch_sampler_class": type(
            batch_sampler
        ).__name__,

        "shuffle": getattr(
            batch_sampler,
            "shuffle",
            None
        ),

        "sampler_seed": getattr(
            batch_sampler,
            "seed",
            None
        ),

        "context_size": getattr(
            loader.dataset,
            "context_size",
            None
        )
    }


# ==========================================
# Copy best weights to CPU
# ==========================================

def copy_model_weights(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor
        in model.state_dict().items()
    }


# ==========================================
# Resumable model training
# ==========================================

def train_model_resumable(
    model,
    train_loader,
    val_loader,
    model_type,
    device,
    pad_id,
    checkpoint_dir,
    run_name,
    learning_rate=0.001,
    num_epochs=10,
    patience=3,
    grad_clip=1.0,
    min_delta=0.0,
    seed=42,
    resume=True
):

    # --------------------------------------
    # Validate configuration
    # --------------------------------------

    if num_epochs < 1:
        raise ValueError(
            "num_epochs must be at least 1."
        )

    if patience < 1:
        raise ValueError(
            "patience must be at least 1."
        )

    if min_delta < 0:
        raise ValueError(
            "min_delta cannot be negative."
        )

    if model_type not in ["ffnn", "rnn", "lstm"]:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    device = torch.device(device)

    model = model.to(device)

    # --------------------------------------
    # Checkpoint paths
    # --------------------------------------

    checkpoint_dir = Path(checkpoint_dir)

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_path = (
        checkpoint_dir / f"{run_name}_latest.pt"
    )

    best_path = (
        checkpoint_dir / f"{run_name}_best.pt"
    )

    # --------------------------------------
    # Optimizer and loss
    # --------------------------------------

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        reduction="sum"
    )

    # --------------------------------------
    # Configuration metadata
    # --------------------------------------

    configuration = {
        "model_type": model_type,

        "model_class": type(model).__name__,

        "model_architecture": str(model),

        "parameters": count_parameters(model),

        "input_vocab_size": model.vocab_size,

        "output_vocab_size": getattr(
            model,
            "output_vocab_size",
            model.vocab_size
        ),

        "pad_id": pad_id,

        "learning_rate": learning_rate,

        "patience": patience,

        "grad_clip": grad_clip,

        "min_delta": min_delta,

        "seed": seed,

        "device_type": device.type,

        "pytorch_version": str(torch.__version__),

        "train_loader": loader_configuration(
            train_loader
        ),

        "val_loader": loader_configuration(
            val_loader
        ),

        "train_fingerprint": dataset_fingerprint(
            train_loader
        ),

        "val_fingerprint": dataset_fingerprint(
            val_loader
        )
    }

    # --------------------------------------
    # Initial training state
    # --------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_perplexity": [],
        "val_perplexity": [],
        "val_top1": [],
        "val_top5": [],
        "epoch_time": []
    }

    best_val_loss = float("inf")

    best_epoch = 0

    best_weights = None

    epochs_without_improvement = 0

    start_epoch = 1

    total_training_time = 0.0

    early_stopped = False

    # --------------------------------------
    # Resume existing training
    # --------------------------------------

    if resume and latest_path.exists():

        print("Loading latest checkpoint...")

        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["configuration"] != configuration:

            raise ValueError(
                "Checkpoint configuration does not "
                "match the current training configuration."
            )

        if num_epochs < checkpoint["epoch"]:

            raise ValueError(
                "Requested epochs cannot be fewer "
                "than completed epochs."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["history"]

        best_val_loss = checkpoint["best_val_loss"]

        best_epoch = checkpoint["best_epoch"]

        best_weights = checkpoint["best_model_state_dict"]

        epochs_without_improvement = (
            checkpoint["epochs_without_improvement"]
        )

        total_training_time = (
            checkpoint["training_time_seconds"]
        )

        early_stopped = checkpoint["early_stopped"]

        start_epoch = checkpoint["epoch"] + 1

        del checkpoint

        print("Checkpoint restored successfully!")

        print("Completed epochs:", start_epoch - 1)

        print("Next epoch:", start_epoch)

        print("Best epoch:", best_epoch)

        print("Best validation loss:", best_val_loss)

    elif latest_path.exists() or best_path.exists():

        raise FileExistsError(
            "Checkpoint files already exist. "
            "Use resume=True or a different run_name."
        )

    else:

        print("Starting a new training run.")

    # --------------------------------------
    # Training information
    # --------------------------------------

    print("-" * 60)

    print("Run:", run_name)

    print("Model:", model_type.upper())

    print("Device:", device)

    print(
        f"Parameters: {count_parameters(model):,}"
    )

    print("Maximum epochs:", num_epochs)

    print("-" * 60)

    # --------------------------------------
    # Training loop
    # --------------------------------------

    for epoch in range(start_epoch, num_epochs + 1):

        if early_stopped:

            print(
                "Early stopping was already triggered."
            )

            break

        set_epoch_seed(
            seed,
            epoch,
            train_loader,
            val_loader
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        epoch_start = time.perf_counter()

        # Training

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            model_type=model_type,
            pad_id=pad_id,
            grad_clip=grad_clip
        )

        # Validation

        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            model_type=model_type,
            pad_id=pad_id
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        total_training_time += epoch_time

        # ----------------------------------
        # Store training history
        # ----------------------------------

        history["train_loss"].append(
            train_metrics["loss"]
        )

        history["val_loss"].append(
            val_metrics["loss"]
        )

        history["train_perplexity"].append(
            train_metrics["perplexity"]
        )

        history["val_perplexity"].append(
            val_metrics["perplexity"]
        )

        history["val_top1"].append(
            val_metrics["top1_accuracy"]
        )

        history["val_top5"].append(
            val_metrics["top5_accuracy"]
        )

        history["epoch_time"].append(
            epoch_time
        )

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val PPL: {val_metrics['perplexity']:.2f} | "
            f"Time: {epoch_time:.2f}s"
        )

        # ----------------------------------
        # Check validation improvement
        # ----------------------------------

        improved = (
            val_metrics["loss"]
            < best_val_loss - min_delta
        )

        if improved:

            best_val_loss = val_metrics["loss"]

            best_epoch = epoch

            best_weights = copy_model_weights(model)

            epochs_without_improvement = 0

            print("  New best validation loss.")

        else:

            epochs_without_improvement += 1

            print(
                "  No improvement: "
                f"{epochs_without_improvement}/{patience}"
            )

        early_stopped = (
            epochs_without_improvement >= patience
        )

        # ----------------------------------
        # Save latest checkpoint
        # ----------------------------------

        latest_checkpoint = {
            "format_version": 1,

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "history": history,

            "best_epoch": best_epoch,

            "best_val_loss": best_val_loss,

            "best_model_state_dict": best_weights,

            "epochs_without_improvement":
                epochs_without_improvement,

            "early_stopped": early_stopped,

            "training_time_seconds":
                total_training_time,

            "configuration": configuration
        }

        atomic_save(
            latest_checkpoint,
            latest_path
        )

        del latest_checkpoint

        print("  Latest checkpoint saved.")

        # ----------------------------------
        # Save separate best checkpoint
        # ----------------------------------

        if improved:

            atomic_save(
                {
                    "epoch": best_epoch,

                    "model_state_dict": best_weights,

                    "val_loss": best_val_loss,

                    "configuration": configuration
                },
                best_path
            )

            print("  Best checkpoint saved.")

        if early_stopped:

            print("Early stopping triggered.")

            break

    # --------------------------------------
    # Restore best model
    # --------------------------------------

    if best_weights is None:

        raise RuntimeError(
            "No valid best model was saved."
        )

    del optimizer

    model.zero_grad(set_to_none=True)

    model.load_state_dict(best_weights)

    model.eval()

    # Recreate best checkpoint if necessary.
    # Latest checkpoint is the source of truth.

    atomic_save(
        {
            "epoch": best_epoch,

            "model_state_dict": best_weights,

            "val_loss": best_val_loss,

            "configuration": configuration
        },
        best_path
    )

    # --------------------------------------
    # Final summary
    # --------------------------------------

    summary = {
        "run_name": run_name,

        "model_type": model_type,

        "parameters": count_parameters(model),

        "best_epoch": best_epoch,

        "best_val_loss": best_val_loss,

        "best_val_perplexity":
            calculate_perplexity(best_val_loss),

        "epochs_completed":
            len(history["train_loss"]),

        "training_time_seconds":
            total_training_time,

        "early_stopped": early_stopped,

        "checkpoint_path": str(best_path),

        "latest_checkpoint_path": str(latest_path)
    }

    print("-" * 60)

    print("Training completed!")

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: {best_val_loss:.4f}"
    )

    print(
        f"Total training time: {total_training_time:.2f}s"
    )

    return model, history, summary