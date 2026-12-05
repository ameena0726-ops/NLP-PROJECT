
from datasets import load_dataset
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt")
nltk.download("punkt_tab")

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

total_sentences = 0

for split in dataset:
    sentences = []

    for line in dataset[split]["text"]:
        line = line.strip()

        if not line or line.startswith("="):
            continue

        sentences.extend(sent_tokenize(line))

    print(f"\n{split.upper()}")
    print("Total sentences:", len(sentences))

    total_sentences += len(sentences)

print("\nTOTAL SENTENCES:", total_sentences)
