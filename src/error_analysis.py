import random
import unicodedata


def is_punctuation(token):

    if not token:
        return False

    return all(
        unicodedata.category(character).startswith("P")
        for character in token
    )


def categorize_prediction(prediction, tokenizer=None):

    predicted = prediction["prediction"]
    target = prediction["target"]

    if predicted is None:
        return "No prediction"

    if predicted == target:
        return "Correct"

    if tokenizer is not None:

        if predicted in tokenizer.all_special_tokens:
            return "Special token prediction"

    if is_punctuation(predicted):
        return "Punctuation prediction"

    if predicted.startswith("##"):
        return "Subword continuation"

    if prediction["top5_correct"]:
        return "Correct target in Top-5"

    return "Requires linguistic analysis"


def analyze_errors(
    evaluation_results,
    tokenizer=None,
    num_examples=10,
    seed=42
):

    incorrect_predictions = [
        prediction
        for prediction in evaluation_results["predictions"]
        if not prediction["top1_correct"]
    ]

    generator = random.Random(seed)

    selected_predictions = generator.sample(
        incorrect_predictions,
        k=min(
            num_examples,
            len(incorrect_predictions)
        )
    )

    analyzed_errors = []

    for prediction in selected_predictions:

        analyzed_errors.append({
            "context": " ".join(
                prediction["context"]
            ),
            "target": prediction["target"],
            "prediction": prediction["prediction"],
            "target_probability":
                prediction["target_probability"],
            "top5_correct":
                prediction["top5_correct"],
            "automatic_category":
                categorize_prediction(
                    prediction,
                    tokenizer
                ),
            "manual_category": "",
            "explanation": ""
        })

    return analyzed_errors