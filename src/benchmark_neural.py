import argparse
import json
import math
import random
import resource
import time

import torch
import torch.nn as nn

from torch.optim import Adam

from .config import SEED, RESULTS_DIR

from .load_data import (
    load_vocabulary,
    create_neural_vocabulary,
    load_encoded_data
)

from .neural_models import (
    FFNNLanguageModel,
    RNNLanguageModel,
    LSTMLanguageModel
)

from .neural_data import create_dataloader

from .neural_training import (
    train_one_epoch,
    evaluate_model,
    count_parameters
)


# ==========================================
# Benchmark configuration
# ==========================================

BENCHMARK_TRAIN_SENTENCES = 256

BENCHMARK_VAL_SENTENCES = 128

NUM_THREADS = 4


# ==========================================
# Utility functions
# ==========================================

def set_seed(seed):

    random.seed(seed)

    torch.manual_seed(seed)


def get_peak_memory_mib():

    # Linux reports ru_maxrss in KiB
    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024
    )


def format_duration(seconds):

    seconds = int(seconds)

    hours, remainder = divmod(
        seconds,
        3600
    )

    minutes, seconds = divmod(
        remainder,
        60
    )

    return (
        f"{hours}h "
        f"{minutes}m "
        f"{seconds}s"
    )


# ==========================================
# Model factory
# ==========================================

def create_model(
    model_name,
    input_vocab_size,
    output_vocab_size,
    pad_id
):

    common_arguments = {
        "vocab_size": input_vocab_size,
        "output_vocab_size": output_vocab_size,
        "pad_id": pad_id
    }

    if model_name == "ffnn":

        return (
            FFNNLanguageModel(
                **common_arguments
            ),
            "ffnn"
        )

    elif model_name == "rnn":

        return (
            RNNLanguageModel(
                **common_arguments
            ),
            "rnn"
        )

    elif model_name == "lstm_1":

        return (
            LSTMLanguageModel(
                **common_arguments,
                num_layers=1
            ),
            "lstm"
        )

    elif model_name == "lstm_2":

        return (
            LSTMLanguageModel(
                **common_arguments,
                num_layers=2
            ),
            "lstm"
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )


# ==========================================
# Benchmark function
# ==========================================

def run_benchmark(
    model_name,
    batch_size,
    max_tokens=None
):

    set_seed(SEED)

    torch.set_num_threads(NUM_THREADS)

    device = torch.device("cpu")

    # ======================================
    # Load actual dataset
    # ======================================

    vocab = load_vocabulary()

    neural_vocab = create_neural_vocabulary(
        vocab
    )

    encoded_data = load_encoded_data()

    input_vocab_size = len(neural_vocab)

    output_vocab_size = len(vocab)

    pad_id = neural_vocab["<pad>"]

    full_train_tokens = sum(
        len(sentence) - 1
        for sentence in encoded_data["train"]
    )

    full_val_tokens = sum(
        len(sentence) - 1
        for sentence in encoded_data["validation"]
    )

    # ======================================
    # Reproducible benchmark subsets
    # ======================================

    rng = random.Random(SEED)

    train_sentences = rng.sample(
        encoded_data["train"],
        BENCHMARK_TRAIN_SENTENCES
    )

    val_sentences = rng.sample(
        encoded_data["validation"],
        BENCHMARK_VAL_SENTENCES
    )

    # Full dataset is no longer required
    del encoded_data

    # ======================================
    # Initialize model
    # ======================================

    model, model_type = create_model(
        model_name=model_name,
        input_vocab_size=input_vocab_size,
        output_vocab_size=output_vocab_size,
        pad_id=pad_id
    )

    model = model.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        reduction="sum"
    )

    # ======================================
    # Create data loaders
    # ======================================

    loader_options = {}

    if model_type in ["rnn", "lstm"]:

        loader_options = {
            "length_bucket": True,
            "max_tokens": max_tokens
        }

    train_loader = create_dataloader(
        sentences=train_sentences,
        model_type=model_type,
        batch_size=batch_size,
        pad_id=pad_id,
        shuffle=True,
        seed=SEED,
        **loader_options
    )

    val_loader = create_dataloader(
        sentences=val_sentences,
        model_type=model_type,
        batch_size=batch_size,
        pad_id=pad_id,
        shuffle=False,
        seed=SEED,
        **loader_options
    )

    # ======================================
    # Display configuration
    # ======================================

    print("=" * 60)

    print("Model:", model_name)

    print("Device:", device)

    print("CPU threads:", NUM_THREADS)

    print("Batch size:", batch_size)

    print("Max tokens:", max_tokens)

    print(
        "Parameters:",
        f"{count_parameters(model):,}"
    )

    print(
        "Benchmark training sentences:",
        len(train_sentences)
    )

    print(
        "Benchmark validation sentences:",
        len(val_sentences)
    )

    print("=" * 60)

    # ======================================
    # Warm-up
    # ======================================

    print("Running warm-up...", flush=True)

    warmup_loader = create_dataloader(
        sentences=train_sentences[:4],
        model_type=model_type,
        batch_size=batch_size,
        pad_id=pad_id,
        shuffle=False,
        seed=SEED,
        **loader_options
    )

    train_one_epoch(
        model=model,
        dataloader=warmup_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        model_type=model_type,
        pad_id=pad_id
    )

    # ======================================
    # Training benchmark
    # ======================================

    print(
        "Running training benchmark...",
        flush=True
    )

    train_start = time.perf_counter()

    train_metrics = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        model_type=model_type,
        pad_id=pad_id
    )

    train_seconds = (
        time.perf_counter() - train_start
    )

    train_tokens_per_second = (
        train_metrics["tokens"]
        / train_seconds
    )

    # ======================================
    # Validation benchmark
    # ======================================

    print(
        "Running validation benchmark...",
        flush=True
    )

    val_start = time.perf_counter()

    val_metrics = evaluate_model(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        model_type=model_type,
        pad_id=pad_id
    )

    val_seconds = (
        time.perf_counter() - val_start
    )

    val_tokens_per_second = (
        val_metrics["tokens"]
        / val_seconds
    )

    # ======================================
    # Estimate full training duration
    # ======================================

    estimated_train_seconds = (
        full_train_tokens
        / train_tokens_per_second
    )

    estimated_val_seconds = (
        full_val_tokens
        / val_tokens_per_second
    )

    estimated_epoch_seconds = (
        estimated_train_seconds
        + estimated_val_seconds
    )

    estimated_10_epochs_seconds = (
        estimated_epoch_seconds * 10
    )

    # ======================================
    # Store results
    # ======================================

    result = {
        "model": model_name,

        "device": str(device),

        "seed": SEED,

        "cpu_threads": NUM_THREADS,

        "batch_size": batch_size,

        "max_tokens": max_tokens,

        "parameters": count_parameters(model),

        "input_vocab_size": input_vocab_size,

        "output_vocab_size": output_vocab_size,

        "benchmark_train_sentences":
            len(train_sentences),

        "benchmark_val_sentences":
            len(val_sentences),

        "benchmark_train_tokens":
            train_metrics["tokens"],

        "benchmark_val_tokens":
            val_metrics["tokens"],

        "train_seconds":
            train_seconds,

        "val_seconds":
            val_seconds,

        "train_tokens_per_second":
            train_tokens_per_second,

        "val_tokens_per_second":
            val_tokens_per_second,

        "peak_process_memory_mib":
            get_peak_memory_mib(),

        "estimated_train_seconds":
            estimated_train_seconds,

        "estimated_val_seconds":
            estimated_val_seconds,

        "estimated_epoch_seconds":
            estimated_epoch_seconds,

        "estimated_10_epochs_seconds":
            estimated_10_epochs_seconds
    }

    # ======================================
    # Print results
    # ======================================

    print("\n" + "=" * 60)

    print("BENCHMARK RESULTS")

    print("=" * 60)

    print(
        "Training tokens:",
        train_metrics["tokens"]
    )

    print(
        "Validation tokens:",
        val_metrics["tokens"]
    )

    print(
        "Training time:",
        f"{train_seconds:.2f}s"
    )

    print(
        "Validation time:",
        f"{val_seconds:.2f}s"
    )

    print(
        "Training throughput:",
        f"{train_tokens_per_second:.2f} tokens/s"
    )

    print(
        "Validation throughput:",
        f"{val_tokens_per_second:.2f} tokens/s"
    )

    print(
        "Peak process RAM:",
        f"{result['peak_process_memory_mib']:.2f} MiB"
    )

    print(
        "Estimated full training epoch:",
        format_duration(
            estimated_train_seconds
        )
    )

    print(
        "Estimated full validation:",
        format_duration(
            estimated_val_seconds
        )
    )

    print(
        "Estimated complete epoch:",
        format_duration(
            estimated_epoch_seconds
        )
    )

    print(
        "Estimated 10 epochs:",
        format_duration(
            estimated_10_epochs_seconds
        )
    )

    # ======================================
    # Save JSON results
    # ======================================

    benchmark_dir = (
        RESULTS_DIR / "benchmarks"
    )

    benchmark_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{model_name}"
        f"_batch{batch_size}"
        f"_tokens{max_tokens}.json"
    )

    output_path = (
        benchmark_dir / filename
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print(
        "\nResults saved to:",
        output_path
    )

    return result


# ==========================================
# Command-line interface
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Benchmark neural language models."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "ffnn",
            "rnn",
            "lstm_1",
            "lstm_2"
        ]
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None
    )

    args = parser.parse_args()

    run_benchmark(
        model_name=args.model,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens
    )


if __name__ == "__main__":

    main()