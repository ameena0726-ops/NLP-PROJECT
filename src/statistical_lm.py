import json
import math
from collections import Counter
from pathlib import Path
from collections import Counter, defaultdict


class NGramLM:
    def __init__(self, sentences, vocab_size, order=2,
                 unk_id=1772, bos_id=1773, smoothing_k=1.0,
                 interpolation=False):

        self.order = order
        self.vocab_size = vocab_size
        self.unk_id = unk_id
        self.bos_id = bos_id
        self.eos_id = 1771
        self.smoothing_k = smoothing_k
        self.interpolation = interpolation

        # Store n-gram counts for orders 1 to N
        self.ngram_counts = {
            n: Counter() for n in range(1, order + 1)
        }

        self.context_counts = {
            n: Counter() for n in range(1, order + 1)
        }

        # Train models
        for sentence in sentences:

            # Remove existing BOS, then add padding for each order
            tokens = sentence[1:] + [self.eos_id]

            for n in range(1, order + 1):

                padded = [bos_id] * (n - 1) + tokens

                for i in range(n - 1, len(padded)):

                    ngram = tuple(padded[i-n+1:i+1])
                    context = ngram[:-1]

                    self.ngram_counts[n][ngram] += 1
                    self.context_counts[n][context] += 1

    def get_probability(self, word, context, n):

        context = list(context)

        if n == 1:
            context = []
        else:
            context = (
                [self.bos_id] * max(0, n - 1 - len(context))
                + context[-(n - 1):]
            )

        context = tuple(context)
        ngram = context + (word,)

        count = self.ngram_counts[n][ngram]
        context_count = self.context_counts[n][context]
        k = self.smoothing_k

        denominator = context_count + k * self.vocab_size

        if denominator == 0:
            return 0.0

        return (count + k) / denominator

    def word_probability(self, word, context=()):

        if not self.interpolation:
            useful_context = context[-(self.order - 1):]
            return self.get_probability(
                word, useful_context, self.order
            )

        # Equal-weight interpolation of all available orders
        probabilities = []

        for n in range(1, self.order + 1):
            probabilities.append(
                self.get_probability(
                    word, context, n
                )
            )

        return sum(probabilities) / len(probabilities)

    def log_prob(self, tokens):

        total_log_probability = 0.0
        history = [self.bos_id]

        # Predict words and EOS; do not predict BOS
        for word in tokens[1:]:

            probability = self.word_probability(
                word, history
            )

            if probability <= 0:
                return float("-inf")

            total_log_probability += math.log(probability)
            history.append(word)

        return total_log_probability

    def next_word_probs(self, context=()):

        probabilities = {}

        for word_id in range(self.vocab_size):

            probabilities[word_id] = self.word_probability(
                word_id, context
            )

        return probabilities


# --------------------------------------------------
# LOAD SAVED DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

with open(DATA_DIR / "tokenized_data.json") as f:
    data = json.load(f)

with open(DATA_DIR / "vocabulary.json") as f:
    vocabulary = json.load(f)

vocab_size = len(vocabulary)

# --------------------------------------------------
# TRAIN FOUR MODELS
# --------------------------------------------------

models = {}

for order in [1, 2, 3, 4]:

    print(f"\nTraining {order}-gram model...")

    models[order] = NGramLM(
        sentences=data["train"],
        vocab_size=vocab_size,
        order=order,
        smoothing_k=1.0
    )

    print(f"{order}-gram model trained successfully!")


# --------------------------------------------------
# TEST MODELS
# --------------------------------------------------

sample_sentence = data["test"][0]

print("\nMODEL TESTING")
print("-" * 45)

for order, model in models.items():

    score = model.log_prob(sample_sentence)

    print(f"{order}-gram log probability: {score}")


# Check next-word probability distribution
bigram = models[2]

context = sample_sentence[1:2]

probabilities = bigram.next_word_probs(context)

print("\nBIGRAM NEXT WORD TEST")
print("Context:", context)
print("Probability sum:", sum(probabilities.values()))

best_words = sorted(
    probabilities.items(),
    key=lambda item: item[1],
    reverse=True
)[:5]

print("Top 5 predicted token IDs:", best_words)

print("\nAll four statistical models completed!")


# --------------------------------------------------
# PERPLEXITY AND ZERO-PROBABILITY EVALUATION
# --------------------------------------------------

def evaluate_model(model, test_sentences):

    total_log_probability = 0.0
    total_words = 0
    zero_probability_count = 0

    for sentence in test_sentences:

        history = [model.bos_id]

        # Exclude BOS, include EOS
        for word in sentence[1:]:

            probability = model.word_probability(
                word, history
            )

            total_words += 1

            if probability <= 0:
                zero_probability_count += 1
            else:
                total_log_probability += math.log(probability)

            history.append(word)

    if zero_probability_count > 0:
        perplexity = float("inf")
    else:
        perplexity = math.exp(
            -total_log_probability / total_words
        )

    zero_rate = (
        zero_probability_count / total_words
    ) * 100

    return perplexity, zero_rate


print("\nPERPLEXITY AND ZERO-PROBABILITY RESULTS")
print("-" * 55)

for order, model in models.items():

    perplexity, zero_rate = evaluate_model(
        model, data["test"]
    )

    print(f"\n{order}-gram model")
    print("Perplexity:", perplexity)
    print("Zero-probability rate:", zero_rate, "%")


# --------------------------------------------------
# ADD-ONE VS ADD-K SMOOTHING EXPERIMENT
# --------------------------------------------------

print("\nADD-ONE VS ADD-K SMOOTHING")
print("-" * 55)

k_values = [1.0, 0.1, 0.01]

for order in [1, 2, 3, 4]:

    print(f"\n{order}-gram model")

    for k in k_values:

        if k == 1.0:
            model = models[order]

        else:
            model = NGramLM(
                sentences=data["train"],
                vocab_size=vocab_size,
                order=order,
                smoothing_k=k
            )

        perplexity, zero_rate = evaluate_model(
            model, data["test"]
        )

        print(
            f"k={k:<5} | "
            f"Perplexity={perplexity:.2f} | "
            f"Zero rate={zero_rate:.2f}%"
        )

print("\nAdd-k experiment completed!")


# --------------------------------------------------
# INTERPOLATION EXPERIMENT
# --------------------------------------------------

print("\nINTERPOLATION EXPERIMENT")
print("-" * 50)

for order in [2, 3, 4]:

    model = NGramLM(
        sentences=data["train"],
        vocab_size=vocab_size,
        order=order,
        smoothing_k=0.01,
        interpolation=True
    )

    perplexity, zero_rate = evaluate_model(
        model, data["test"]
    )

    print(f"\n{order}-gram interpolation model")
    print("Perplexity:", round(perplexity, 2))
    print("Zero-probability rate:", round(zero_rate, 2), "%")

print("\nInterpolation experiment completed!")

from collections import Counter, defaultdict

class NGramModel:
    def __init__(self, n, sentences, k=1.0):
        self.n = n
        self.k = k
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocabulary = set()


        for sentence in sentences:
            tokens = ["<s>"] * (n - 1) + sentence + ["</s>"]
            self.vocabulary.update(tokens)

            for i in range(n - 1, len(tokens)):
                ngram = tuple(tokens[i - n + 1:i + 1])
                context = ngram[:-1]

                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1

        self.vocab_size = len(self.vocabulary)

    
    def get_probability(self, word, context):
        context = tuple(context)

        # If unigram, use unigram probability
        if self.n == 1:
            count = self.ngram_counts[(word,)]
            total = self.context_counts[()]
            return (count + self.k) / (
                total + self.k * self.vocab_size
            )

        # If context is unseen, back off to shorter context
        if self.context_counts[context] == 0:
            shorter_context = context[1:]
            return self.get_probability(word, shorter_context)

        ngram = context + (word,)
        count = self.ngram_counts[ngram]
        total = self.context_counts[context]

        return (count + self.k) / (
            total + self.k * self.vocab_size
        )

    def next_word_probs(self, context):
        context = tuple(context[-(self.n - 1):])

        probabilities = {}

        for word in self.vocabulary:
            ngram = context + (word,)

            count = self.ngram_counts[ngram]
            context_count = self.context_counts[context]

            probability = (
                (count + self.k) /
                (context_count + self.k * self.vocab_size)
            )

            probabilities[word] = probability

        return probabilities


# MARKOV MODEL EXPERIMENT
print("\nMARKOV MODEL EXPERIMENT")
print("-" * 50)

# First-order Markov model (Bigram)
markov_model = models[2]

context = [1307]  # Previous word ID

probabilities = markov_model.next_word_probs(context)

top_predictions = sorted(
    probabilities.items(),
    key=lambda x: x[1],
    reverse=True
)[:5]

print("Markov Model: First-order (Bigram)")
print("Previous word ID:", context[0])
print("Top 5 next-word predictions:")

for word_id, probability in top_predictions:
    print(word_id, probability)

print("Markov model experiment completed!")


import matplotlib.pyplot as plt
from pathlib import Path

# Perplexity comparison graph
orders = ["Unigram", "Bigram", "Trigram", "4-gram"]
perplexities = [
    981.26,
    501.86,
    3176.06,
    11847.91
]

plt.figure(figsize=(9, 5))
plt.bar(orders, perplexities)
plt.title("Perplexity Comparison of N-gram Models")
plt.xlabel("N-gram Models")
plt.ylabel("Perplexity")
plt.tight_layout()

output_dir = Path("results/plots")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(output_dir / "perplexity_comparison.png")
plt.show()

print("Perplexity comparison graph saved!")


import matplotlib.pyplot as plt
from pathlib import Path

Path("results/plots").mkdir(parents=True, exist_ok=True)

# Data sparsity experiment
data_percentages = [10, 25, 50, 100]
sparsity_ppl = [2327.78, 2078.24, 1823.19, 1530.04]

plt.figure(figsize=(8, 5))
plt.plot(data_percentages, sparsity_ppl, marker="o")
plt.title("Effect of Training Data Size on Perplexity")
plt.xlabel("Training Data (%)")
plt.ylabel("Perplexity")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/plots/data_sparsity.png")
plt.show()

print("Data sparsity graph saved!")


import matplotlib.pyplot as plt
from pathlib import Path

Path("results/plots").mkdir(parents=True, exist_ok=True)

# Context growth experiment
ngram_orders = ["Unigram", "Bigram", "Trigram", "4-gram"]
context_counts = [1, 66447, 654469, 1354427]

plt.figure(figsize=(9, 5))
plt.bar(ngram_orders, context_counts)

plt.title("Context Growth in N-gram Models")
plt.xlabel("N-gram Model")
plt.ylabel("Number of Unique Contexts")

plt.tight_layout()
plt.savefig("results/plots/context_growth.png")
plt.show()

print("Context growth graph saved!")


import matplotlib.pyplot as plt
from pathlib import Path

Path("results/plots").mkdir(parents=True, exist_ok=True)

# Top-k prediction accuracy
accuracy_types = ["Top-1", "Top-5"]
accuracies = [18.57, 28.33]

plt.figure(figsize=(7, 5))
plt.bar(accuracy_types, accuracies)

plt.title("Top-1 vs Top-5 Prediction Accuracy")
plt.xlabel("Prediction Metric")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()
plt.savefig("results/plots/top_k_accuracy.png")
plt.show()

print("Top-k accuracy graph saved!")





