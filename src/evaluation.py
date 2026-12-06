import heapq


# ==========================================
# Top-k predictions
# ==========================================

def get_top_k_predictions(probabilities, k=5):
    """
    Return the k words with the highest probabilities
    without sorting the entire vocabulary.
    """

    return heapq.nlargest(
        k,
        probabilities.items(),
        key=lambda item: item[1]
    )


# ==========================================
# Shared last-word prediction evaluation
# ==========================================

def evaluate_last_word(model, examples):
    """
    Evaluate a language model on a shared
    last-word prediction dataset.

    Each example contains:
        context: list of preceding tokens
        target: correct final word
    """

    total = 0
    top1_correct = 0
    top5_correct = 0
    zero_probability_count = 0

    predictions = []

    for example in examples:

        context = example["context"]
        target = example["target"]

        probabilities = model.next_word_probs(
            context
        )

        top5 = get_top_k_predictions(
            probabilities,
            k=5
        )

        top5_words = [
            word for word, probability in top5
        ]

        predicted_word = (
            top5_words[0] if top5_words else None
        )

        target_probability = probabilities.get(
            target,
            0.0
        )

        is_top1_correct = predicted_word == target

        is_top5_correct = target in top5_words

        if is_top1_correct:
            top1_correct += 1

        if is_top5_correct:
            top5_correct += 1

        if target_probability == 0.0:
            zero_probability_count += 1

        predictions.append({
            "context": context,
            "target": target,
            "prediction": predicted_word,
            "top5_predictions": top5,
            "target_probability": target_probability,
            "top1_correct": is_top1_correct,
            "top5_correct": is_top5_correct
        })

        total += 1

    if total == 0:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    return {
        "total_examples": total,

        "top1_accuracy":
            100 * top1_correct / total,

        "top5_accuracy":
            100 * top5_correct / total,

        "zero_probability_rate":
            100 * zero_probability_count / total,

        "predictions": predictions
    }


# ==========================================
# Single WordPiece validation
# ==========================================

def is_single_wordpiece(word, tokenizer):
    """
    Check whether a word can be represented
    by exactly one valid BERT WordPiece token.
    """

    token_ids = tokenizer.encode(
        word,
        add_special_tokens=False
    )

    if len(token_ids) != 1:
        return False

    token_id = token_ids[0]

    # Exclude BERT special tokens
    if token_id in tokenizer.all_special_ids:
        return False

    token = tokenizer.convert_ids_to_tokens(
        token_id
    )

    # Exclude subword continuation tokens
    if token.startswith("##"):
        return False

    return token == word


# ==========================================
# Shared evaluation dataset filtering
# ==========================================

def filter_shared_examples(
    examples,
    vocab,
    tokenizer
):
    """
    Retain examples whose target word:

    1. Exists in the shared word-level vocabulary.
    2. Is not a special token.
    3. Can be represented by one BERT WordPiece.

    This ensures fair last-word prediction
    comparisons across language models.
    """

    filtered_examples = []

    statistics = {
        "total_examples": len(examples),
        "excluded_oov": 0,
        "excluded_wordpiece": 0,
        "retained_examples": 0
    }

    # Support both toy and actual vocabularies
    special_tokens = {
        "<s>",
        "</s>",
        "<pad>",
        "<unk>",
        "<UNK>"
    }

    for example in examples:

        target = example["target"]

        # Exclude unknown and special tokens
        if (
            target not in vocab
            or target in special_tokens
        ):

            statistics["excluded_oov"] += 1

            continue

        # Exclude targets requiring multiple WordPieces
        if not is_single_wordpiece(
            target,
            tokenizer
        ):

            statistics["excluded_wordpiece"] += 1

            continue

        filtered_examples.append(example)

    statistics["retained_examples"] = len(
        filtered_examples
    )

    return filtered_examples, statistics