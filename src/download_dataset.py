from datasets import load_dataset

# Download WikiText-2
dataset = load_dataset("Salesforce/wikitext",
    "wikitext-2-raw-v1") 

# Display dataset information
print(dataset)

# Count non-empty lines in each split
for split in dataset:
    lines = [
        line for line in dataset[split]["text"]
        if line.strip()
    ]

    print(f"\n{split.upper()}")
    print("Non-empty lines:", len(lines))
    print("First 5 lines:", lines[:5])
