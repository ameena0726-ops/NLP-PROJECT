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
# Validate loss configuration
# ==========================================

def validate_criterion(criterion, pad_id):

    if not isinstance(criterion, nn.CrossEntropyLoss):

        raise ValueError(
            "Criterion must be CrossEntropyLoss."
        )

    if criterion.ignore_index != pad_id:

        raise ValueError(
            "Criterion ignore_index must match pad_id."
        )

    if criterion.reduction != "sum":

        raise ValueError(
            "Criterion reduction must be 'sum'."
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

    validate_criterion(criterion, pad_id)

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in dataloader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Flatten target tokens
        flat_targets = targets.reshape(-1)

        # Count non-padding targets
        valid_tokens = (
            flat_targets != pad_id
        ).sum().item()

        # Skip batches without valid targets
        if valid_tokens == 0:
            continue

        # Reset gradients efficiently
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        logits = get_logits(
            model,
            inputs,
            model_type
        )

        # Actual output vocabulary size
        vocab_size = logits.size(-1)

        # Flatten predictions
        flat_logits = logits.reshape(
            -1, vocab_size
        )

        # Sum of valid token-level losses
        # Padding targets are ignored
        loss_sum = criterion(
            flat_logits,
            flat_targets
        )

        # Average loss for this batch
        loss = loss_sum / valid_tokens

        # Detect numerical instability
        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Non-finite training loss detected "
                f"for {model_type}."
            )

        # Backpropagation
        loss.backward()

        # Gradient clipping for recurrent models
        if model_type in ["rnn", "lstm"]:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip,
                error_if_nonfinite=True
            )

        # Update parameters
        optimizer.step()

        # Accumulate token-level loss
        total_loss += loss_sum.item()
        total_tokens += valid_tokens

        # Release references to large tensors
        del logits
        del flat_logits
        del loss
        del loss_sum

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

    validate_criterion(criterion, pad_id)

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    correct_top1 = 0
    correct_top5 = 0

    with torch.no_grad():

        for inputs, targets in dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            flat_targets = targets.reshape(-1)

            # Identify valid prediction positions
            valid_mask = flat_targets != pad_id

            valid_tokens = valid_mask.sum().item()

            if valid_tokens == 0:
                continue

            # Forward propagation
            logits = get_logits(
                model,
                inputs,
                model_type
            )

            vocab_size = logits.size(-1)

            flat_logits = logits.reshape(
                -1, vocab_size
            )

            # Calculate summed cross-entropy loss
            loss_sum = criterion(
                flat_logits,
                flat_targets
            )

            if not torch.isfinite(loss_sum).item():

                raise RuntimeError(
                    f"Non-finite evaluation loss detected "
                    f"for {model_type}."
                )

            total_loss += loss_sum.item()
            total_tokens += valid_tokens

            # ======================================
            # Top-1 accuracy
            # ======================================

            top1_predictions = flat_logits.argmax(
                dim=-1
            )

            top1_matches = (
                top1_predictions == flat_targets
            )

            correct_top1 += (
                top1_matches & valid_mask
            ).sum().item()

            # ======================================
            # Top-5 accuracy
            # ======================================

            k = min(5, vocab_size)

            top5_predictions = flat_logits.topk(
                k=k,
                dim=-1
            ).indices

            top5_matches = (
                top5_predictions
                == flat_targets.unsqueeze(1)
            ).any(dim=1)

            correct_top5 += (
                top5_matches & valid_mask
            ).sum().item()

            # Release references to large tensors
            del logits
            del flat_logits
            del loss_sum
            del top1_predictions
            del top5_predictions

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

    # Validate training configuration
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

    model = model.to(device)

    # Adam optimizer
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Padding is ignored even when its ID
    # is outside the output vocabulary
    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        reduction="sum"
    )

    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Store training history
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

    print(
        "Input vocabulary:",
        model.vocab_size
    )

    print(
        "Output vocabulary:",
        getattr(
            model,
            "output_vocab_size",
            model.vocab_size
        )
    )

    print("Padding ID:", pad_id)

    print("-" * 60)

    for epoch in range(1, num_epochs + 1):

        epoch_start = time.perf_counter()

        # ======================================
        # Training
        # ======================================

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

        # ======================================
        # Validation
        # ======================================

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

        # ======================================
        # Store training history
        # ======================================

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

        # ======================================
        # Check for validation improvement
        # ======================================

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

                    "model_type": model_type,

                    "input_vocab_size":
                        model.vocab_size,

                    "output_vocab_size":
                        getattr(
                            model,
                            "output_vocab_size",
                            model.vocab_size
                        ),

                    "pad_id": pad_id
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

    # ==========================================
    # Restore the best model
    # ==========================================

    if best_epoch == 0:

        raise RuntimeError(
            "Training completed without saving "
            "a valid checkpoint."
        )

    # Optimizer is no longer needed
    del optimizer

    model.zero_grad(set_to_none=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    del checkpoint

    model.eval()

    # ==========================================
    # Training summary
    # ==========================================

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