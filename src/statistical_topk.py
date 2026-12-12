import json
import gc
import csv
import heapq
import time

from pathlib import Path
from collections import defaultdict

from src.statistical_lm import NGramLM, ChainRuleLM

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset/processed"
RESULTS = ROOT / "results/part2"

data = json.loads(
    (DATA / "tokenized_data.json").read_text()
)

vocab = json.loads(
    (DATA / "vocabulary.json").read_text()
)

V = len(vocab)
bos = vocab["<s>"]
inverse = {v: k for k, v in vocab.items()}

train = data["train"]
test = data["test"]

results = []
predictions = {}

def top5(counts):
    ranked = heapq.nsmallest(
        5,
        counts.items(),
        key=lambda x: (-x[1], x[0])
    )

    ids = [word for word, count in ranked]

    # Deterministic tie-breaking for unseen words
    if len(ids) < 5:
        for word in range(V):
            if word not in counts:
                ids.append(word)
            if len(ids) == 5:
                break

    return tuple(ids)


for order in [2, 3, 4, 0]:

    name = {
        2: "Bigram",
        3: "Trigram",
        4: "4-gram",
        0: "Chain Rule"
    }[order]

    print(f"\nEvaluating {name}...", flush=True)
    start = time.time()

    if order:
        model = NGramLM(
            train,
            V,
            order=order,
            bos_id=bos,
            unk_id=vocab["<UNK>"],
            smoothing_k=0
        )

        transitions = defaultdict(dict)

        for ngram, count in model.ngram_counts[order].items():
            transitions[ngram[:-1]][ngram[-1]] = count

        ranking = {
            context: top5(counts)
            for context, counts in transitions.items()
        }

        del transitions, model
        gc.collect()

    else:
        model = ChainRuleLM(train, V)

    total = 0
    hits1 = 0
    hits5 = 0
    unseen = 0
    model_predictions = []

    default = tuple(range(5))

    for sentence in test:

        sentence_predictions = []
        node = model.root if not order else None

        for i, target in enumerate(sentence[1:], 1):

            if order:
                context = tuple(
                    ([bos] * (order - 1) + sentence[:i])
                    [-(order - 1):]
                )

                ranked = ranking.get(context, default)

                if context not in ranking:
                    unseen += 1

            else:
                children = node[1] if node else {}

                counts = {
                    word: child[0]
                    for word, child in children.items()
                }

                ranked = top5(counts)

                if not children:
                    unseen += 1

                node = children.get(target)

            hits1 += int(target == ranked[0])
            hits5 += int(target in ranked)
            total += 1

            sentence_predictions.append(ranked[0])

        model_predictions.append(sentence_predictions)

    predictions[name] = model_predictions

    for smoothing in [0, 1]:
        results.append({
            "model": name,
            "smoothing_k": smoothing,
            "test_targets": total,
            "top1_accuracy": 100 * hits1 / total,
            "top5_accuracy": 100 * hits5 / total,
            "unseen_context_pct": 100 * unseen / total
        })

    print("Targets:", total)
    print(f"Top-1: {100 * hits1 / total:.4f}%")
    print(f"Top-5: {100 * hits5 / total:.4f}%")
    print(f"Time: {time.time() - start:.2f}s")

    if order:
        del ranking
    else:
        del model, node, children, counts

    gc.collect()

    with open(
        RESULTS / "statistical_topk.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)


# Extract real examples from the test dataset

examples = []
limits = {"longer_helps": 0, "longer_hurts": 0}

for si, sentence in enumerate(test):

    for i, target in enumerate(sentence[1:], 1):

        if i < 4:
            continue

        word = inverse[target]

        if not word.isalpha():
            continue

        bigram = predictions["Bigram"][si][i-1]
        longer = predictions["4-gram"][si][i-1]

        if longer == target and bigram != target:
            category = "longer_helps"

        elif bigram == target and longer != target:
            category = "longer_hurts"

        else:
            continue

        if limits[category] >= 2:
            continue

        examples.append({
            "category": category,
            "sentence_index": si,
            "context": " ".join(
                inverse[w] for w in sentence[max(1,i-12):i]
            ),
            "actual_word": word,
            "bigram_prediction": inverse[bigram],
            "fourgram_prediction": inverse[longer]
        })

        limits[category] += 1

    if all(n >= 2 for n in limits.values()):
        break

assert all(n == 2 for n in limits.values()), limits

with open(
    RESULTS / "context_length_examples.csv",
    "w",
    newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(examples[0])
    )
    writer.writeheader()
    writer.writerows(examples)

print("\nPASS: Statistical top-k evaluation saved.")
print("PASS: Four real context examples saved.")
