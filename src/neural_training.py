import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
# ==========================================
# Utility functions
# ==========================================

def calculate_perplexity(loss):

    try:
        return math.exp(loss)

    except OverflowError:
        return float("inf")


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def get_logits(model, inputs, model_type):

    if model_type == "ffnn":

        return model(inputs)

    elif model_type in ["rnn", "lstm"]:

        logits, _ = model(inputs)

        return logits

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )
    # ==========================================
# Train one epoch
# ==========================================

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    model_type,
    pad_id,
    grad_clip=1.0
):

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in dataloader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        # Forward propagation
        logits = get_logits(
            model,
            inputs,
            model_type
        )

        # Flatten predictions and targets
        vocab_size = logits.size(-1)

        flat_logits = logits.reshape(
            -1, vocab_size
        )

        flat_targets = targets.reshape(-1)

        # Count non-padding targets
        valid_tokens = (
            flat_targets != pad_id
        ).sum().item()

        if valid_tokens == 0:
            continue

        # Sum of token-level losses
        loss_sum = criterion(
            flat_logits,
            flat_targets
        )

        # Average loss for this batch
        loss = loss_sum / valid_tokens

        # Backpropagation
        loss.backward()

        # Gradient clipping for recurrent models
        if model_type in ["rnn", "lstm"]:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip
            )

        # Update parameters
        optimizer.step()

        # Accumulate token-level loss
        total_loss += loss_sum.item()
        total_tokens += valid_tokens

    if total_tokens == 0:

        raise ValueError(
            "No valid training tokens found."
        )

    average_loss = total_loss / total_tokens

    return {
        "loss": average_loss,
        "perplexity": calculate_perplexity(
            average_loss
        ),
        "tokens": total_tokens
    }
# ==========================================
# Evaluate model
# ==========================================

def evaluate_model(
    model,
    dataloader,
    criterion,
    device,
    model_type,
    pad_id
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    correct_top1 = 0
    correct_top5 = 0

    with torch.no_grad():

        for inputs, targets in dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = get_logits(
                model,
                inputs,
                model_type
            )

            vocab_size = logits.size(-1)

            flat_logits = logits.reshape(
                -1, vocab_size
            )

            flat_targets = targets.reshape(-1)

            # Ignore padding positions
            valid_mask = flat_targets != pad_id

            valid_tokens = valid_mask.sum().item()

            if valid_tokens == 0:
                continue

            # Calculate total loss
            loss_sum = criterion(
                flat_logits,
                flat_targets
            )

            total_loss += loss_sum.item()
            total_tokens += valid_tokens

            # Keep only valid prediction positions
            valid_logits = flat_logits[valid_mask]

            valid_targets = flat_targets[valid_mask]

            # Top-1 accuracy
            top1_predictions = valid_logits.argmax(
                dim=-1
            )

            correct_top1 += (
                top1_predictions == valid_targets
            ).sum().item()

            # Top-5 accuracy
            k = min(5, vocab_size)

            top5_predictions = valid_logits.topk(
                k=k,
                dim=-1
            ).indices

            correct_top5 += (
                top5_predictions
                == valid_targets.unsqueeze(1)
            ).any(dim=1).sum().item()

    if total_tokens == 0:

        raise ValueError(
            "No valid evaluation tokens found."
        )

    average_loss = total_loss / total_tokens

    return {
        "loss": average_loss,

        "perplexity": calculate_perplexity(
            average_loss
        ),

        "top1_accuracy": (
            correct_top1 / total_tokens
        ) * 100,

        "top5_accuracy": (
            correct_top5 / total_tokens
        ) * 100,

        "tokens": total_tokens
    }
# ==========================================
# Complete model training
# ==========================================

def train_model(
    model,
    train_loader,
    val_loader,
    model_type,
    device,
    pad_id,
    checkpoint_path,
    learning_rate=0.001,
    num_epochs=10,
    patience=3,
    grad_clip=1.0,
    min_delta=0.0
):

    model = model.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        reduction="sum"
    )

    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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
    epochs_without_improvement = 0

    training_start = time.perf_counter()

    print("Training started")
    print("Model:", model_type.upper())

    print(
        f"Parameters: {count_parameters(model):,}"
    )

    print("Device:", device)
    print("-" * 60)

    for epoch in range(1, num_epochs + 1):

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

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        # Store training history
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

        history["epoch_time"].append(epoch_time)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val PPL: {val_metrics['perplexity']:.2f} | "
            f"Time: {epoch_time:.2f}s"
        )

        # Check for improvement
        if (
            val_metrics["loss"]
            < best_val_loss - min_delta
        ):

            best_val_loss = val_metrics["loss"]

            best_epoch = epoch

            epochs_without_improvement = 0

            # Save best checkpoint
            torch.save(
                {
                    "epoch": epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "val_loss": best_val_loss,

                    "model_type": model_type
                },
                checkpoint_path
            )

            print("  Best model saved.")

        else:

            epochs_without_improvement += 1

            print(
                "  No improvement: "
                f"{epochs_without_improvement}"
                f"/{patience}"
            )

            # Early stopping
            if epochs_without_improvement >= patience:

                print("Early stopping triggered.")

                break

    total_training_time = (
        time.perf_counter() - training_start
    )

    # Restore the best model
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    summary = {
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

        "checkpoint_path":
            str(checkpoint_path)
    }

    print("-" * 60)
    print("Training completed!")
    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Total training time: "
        f"{total_training_time:.2f}s"
    )

    return model, history, summary