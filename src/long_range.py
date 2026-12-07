import math


def create_dependency_examples(
    deciding_words,
    target_words,
    fillers,
    prefix=None
):
    """
    Create paired examples with different
    dependency distances.
    """

    if len(deciding_words) != 2:
        raise ValueError("Exactly two deciding words required.")

    if len(target_words) != 2:
        raise ValueError("Exactly two target words required.")

    if prefix is None:
        prefix = ["<s>"]

    examples = []

    for filler in fillers:

        for index in range(2):

            context = (
                list(prefix)
                + [deciding_words[index]]
                + list(filler)
            )

            examples.append({
                "context": context,
                "deciding_word": deciding_words[index],
                "target": target_words[index],
                "alternative_target": target_words[1 - index],
                "distance": len(filler) + 1
            })

    return examples


def evaluate_long_range(model, examples):
    """
    Evaluate whether a model prefers the correct
    target over an alternative target.
    """

    results = []

    for example in examples:

        probabilities = model.next_word_probs(
            example["context"]
        )

        target_probability = probabilities.get(
            example["target"],
            0.0
        )

        alternative_probability = probabilities.get(
            example["alternative_target"],
            0.0
        )

        correct = (
            target_probability
            > alternative_probability
        )

        tie = (
            target_probability
            == alternative_probability
        )

        epsilon = 1e-12

        log_probability_margin = (
            math.log(max(target_probability, epsilon))
            - math.log(max(alternative_probability, epsilon))
        )

        results.append({
            **example,
            "target_probability": target_probability,
            "alternative_probability": alternative_probability,
            "correct": correct,
            "tie": tie,
            "log_probability_margin": log_probability_margin
        })

    return results


def summarize_long_range(results):
    """
    Aggregate results by dependency distance.
    """

    grouped = {}

    for result in results:

        distance = result["distance"]

        if distance not in grouped:
            grouped[distance] = []

        grouped[distance].append(result)

    summary = []

    for distance, group in sorted(grouped.items()):

        total = len(group)

        correct_count = sum(
            result["correct"]
            for result in group
        )

        tie_count = sum(
            result["tie"]
            for result in group
        )

        average_margin = sum(
            result["log_probability_margin"]
            for result in group
        ) / total

        summary.append({
            "distance": distance,
            "examples": total,
            "accuracy": 100 * correct_count / total,
            "tie_rate": 100 * tie_count / total,
            "average_log_margin": average_margin
        })

    return summary