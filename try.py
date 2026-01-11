# aot_train_large.py

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split

# -------------------------
# 1. Stream CSV in chunks
# -------------------------
chunks = []
for chunk in pd.read_csv("data.csv", chunksize=10000):  # load 10k rows at a time
    chunks.append(chunk)
df = pd.concat(chunks)

print(f"Total dialogues: {len(df)}")
print("Dialogue counts per character:")
print(df['character'].value_counts())

# -------------------------
# 2. Train/test split
# -------------------------
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df['character'],
    random_state=42
)

# -------------------------
# 3. Convert to HuggingFace DatasetDict (stream-friendly)
# -------------------------
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)
dataset = DatasetDict({"train": train_dataset, "test": test_dataset})

# -------------------------
# 4. Dynamic label mapping
# -------------------------
labels = df['character'].unique().tolist()
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

def add_labels(example):
    example["label"] = label2id[example["character"]]
    return example

dataset = dataset.map(add_labels, batched=False)

# -------------------------
# 5. Tokenization
# -------------------------
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["dialogue"], padding="max_length", truncation=True)

dataset = dataset.map(tokenize_function, batched=True)

# -------------------------
# 6. Load model
# -------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

# -------------------------
# 7. Training arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,  # increase if GPU memory allows
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
)

# -------------------------
# 8. Trainer and train
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

trainer.train()
trainer.save_model("./aot-model")
print("Model saved at ./aot-model")
