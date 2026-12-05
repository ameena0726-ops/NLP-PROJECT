import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    DataCollatorForLanguageModeling
)


class BertMLMDataset(Dataset):

    def __init__(
        self,
        sentences,
        tokenizer,
        max_length=64
    ):

        self.sentences = [
            sentence.strip()
            for sentence in sentences
            if isinstance(sentence, str)
            and sentence.strip()
        ]

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):

        return len(self.sentences)

    def __getitem__(self, index):

        sentence = self.sentences[index]

        encoded = self.tokenizer(
            sentence,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_special_tokens_mask=True
        )

        return encoded


def create_mlm_dataloader(
    sentences,
    tokenizer,
    batch_size=8,
    max_length=64,
    mlm_probability=0.15,
    shuffle=False,
    seed=42
):

    dataset = BertMLMDataset(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=max_length
    )

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
        seed=seed
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=0
    )