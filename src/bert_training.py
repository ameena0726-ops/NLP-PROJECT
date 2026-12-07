import time

import torch


def train_mlm_epoch(
    model,
    dataloader,
    optimizer,
    device,
    grad_clip=1.0
):

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        valid_tokens = (
            batch["labels"] != -100
        ).sum().item()

        # A small batch may contain no selected tokens
        if valid_tokens == 0:
            continue

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)

        loss = outputs.loss

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite MLM loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip
        )

        optimizer.step()

        total_loss += (
            loss.item() * valid_tokens
        )

        total_tokens += valid_tokens

    if total_tokens == 0:

        raise ValueError(
            "No valid MLM prediction targets."
        )

    return {
        "loss": total_loss / total_tokens,
        "masked_tokens": total_tokens
    }


def evaluate_mlm(
    model,
    dataloader,
    device
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for batch in dataloader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            valid_tokens = (
                batch["labels"] != -100
            ).sum().item()

            if valid_tokens == 0:
                continue

            outputs = model(**batch)

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite MLM loss.")

            total_loss += (
                loss.item() * valid_tokens
            )

            total_tokens += valid_tokens

    if total_tokens == 0:

        raise ValueError(
            "No valid MLM validation targets."
        )

    return {
        "loss": total_loss / total_tokens,
        "masked_tokens": total_tokens
    }


def train_bert_model(
    model,
    train_loader,
    val_loader_factory,
    device,
    checkpoint_path,
    learning_rate=2e-5,
    num_epochs=3,
    patience=2,
    grad_clip=1.0
):

    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "epoch_time": []
    }

    best_val_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    checkpoint_path.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    for epoch in range(1, num_epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = train_mlm_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=grad_clip
        )

        # Recreate validation masking with the same seed
        val_loader = val_loader_factory()

        val_metrics = evaluate_mlm(
            model=model,
            dataloader=val_loader,
            device=device
        )

        train_loss = train_metrics["loss"]

        val_loss = val_metrics["loss"]

        history["train_loss"].append(train_loss)

        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

            model.save_pretrained(
                checkpoint_path
            )

            print("Best checkpoint saved")

        else:

            epochs_without_improvement += 1

        history["epoch_time"].append(
            time.perf_counter() - epoch_start
        )

        if epochs_without_improvement >= patience:

            print("Early stopping triggered")

            break

    training_time = (
        time.perf_counter() - start_time
    )

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": len(
            history["train_loss"]
        ),
        "training_time_seconds": training_time,
        "checkpoint_path": str(checkpoint_path)
    }

    return model, history, summary