import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
)
from datasets import load_dataset
import os

# ===================== CONFIG =====================
MODEL_NAME = "google/gemma-2b"          # Base model (not instruct version)
DATA_DIR = "data/company_data"          # Put ALL your .txt files here
OUTPUT_DIR = "output/gemma-company-pt"
MAX_LENGTH = 1024
EPOCHS = 3
LR = 2e-5
BATCH_SIZE = 1                          # Keep 1 for 2B model on consumer GPU
GRAD_ACC = 8
# =================================================

print("🔄 Loading Gemma-2B base model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,
)

# Load your company data (any number of .txt files)
print(f"📂 Loading corpus from {DATA_DIR}/*.txt")
dataset = load_dataset(
    "text",
    data_files={"train": f"{DATA_DIR}/*.txt"},
    split="train"
)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,   # faster for pretraining
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    num_proc=os.cpu_count(),
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,   # Causal LM = continued pretraining
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=LR,
    warmup_steps=100,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    fp16=True,
    report_to="none",
    dataloader_num_workers=os.cpu_count(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

print("🏋️  Starting Continued Pretraining (DAPT) on your data...")
trainer.train()

# Save final model
final_path = f"{OUTPUT_DIR}-final"
trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)
print(f"✅ Training finished! Model saved at: {final_path}")
