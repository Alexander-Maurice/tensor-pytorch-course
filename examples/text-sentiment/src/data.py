from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

MODEL_ID = "cointegrated/rubert-tiny2"


def get_data():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dataset = load_dataset("csv", data_files={
        "train": "train.csv",
        "validation": "validation.csv",
        "test": "test.csv",
    })

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    encoded = dataset.map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return tokenizer, encoded, collator
