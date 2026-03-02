#!/bin/bash
# ===================================================================
# trainingllm.sh
# One-click project creator for Continued Pretraining (DAPT)
# on Gemma-2B using YOUR company data → no RAG, knowledge baked in
# ===================================================================

set -e  # Exit immediately if any command fails

PROJECT_NAME="my-company-gemma-pretrain"
echo "🚀 Creating full training project: $PROJECT_NAME"

# Create project skeleton
mkdir -p "$PROJECT_NAME"/{data/company_data,output,scripts}
cd "$PROJECT_NAME"

# 1. requirements.txt
cat << EOF > requirements.txt
torch --index-url https://download.pytorch.org/whl/cu121
transformers>=4.45.0
datasets
accelerate
sentencepiece
huggingface_hub
EOF

# 2. train.py  (Continued Pretraining - exactly what you asked for)
cat << 'PYEOF' > train.py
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
PYEOF

# 3. test.py  (quick test after training)
cat << 'TESTEOF' > test.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "output/gemma-company-pt-final"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
)

prompt = "Explain our company's security architecture in detail."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=300,
    temperature=0.7,
    do_sample=True,
    top_p=0.95,
)

print("\n" + "="*80)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
print("="*80)
TESTEOF

# 4. README.md
cat << EOF > README.md
# My Company Gemma-2B Pretrained Model

## What this does
- Continued pretraining (DAPT) on YOUR data only
- Knowledge is baked into the model weights (no RAG at runtime)
- Perfect for stable company policies, glossary, architecture, etc.

## Quick Start
1. \`pip install -r requirements.txt\`
2. \`huggingface-cli login\`   ← (required for Gemma)
3. Put all your declarative .txt files inside \`data/company_data/\`
   (Example: policy.txt, architecture.txt, glossary.txt)
4. \`python train.py\`
5. \`python test.py\`  ← test it!

## For Ollama (after training)
\`\`\`bash
# Install llama.cpp (once)
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make -j

# Convert HF → GGUF (Q4_K_M recommended)
python convert_hf_to_gguf.py ../my-company-gemma-pretrain/output/gemma-company-pt-final --outfile gemma-company.gguf --outtype q4_k_m

# Create Modelfile
cat << MOD > Modelfile
FROM ./gemma-company.gguf
PARAMETER temperature 0.7
MOD

ollama create mycompany-gemma -f Modelfile
ollama run mycompany-gemma
\`\`\`

You now have a private, fully internalized company LLM! 🎉
EOF

# 5. Empty sample data file (so user sees structure)
cat << EOF > data/company_data/sample_knowledge.txt
Our company uses zero-trust architecture.
Every internal service requires mutual TLS 1.3.
The payments platform is written in Go with PostgreSQL.
All code is reviewed by at least two senior engineers before merging.
EOF

echo ""
echo "✅ Project successfully created in folder: $PROJECT_NAME"
echo ""
echo "Next steps:"
echo "   cd $PROJECT_NAME"
echo "   pip install -r requirements.txt"
echo "   huggingface-cli login          # (accept Gemma terms first on huggingface.co)"
echo "   # Put your real .txt files in data/company_data/"
echo "   python train.py"
echo ""
echo "When training finishes, run: python test.py"
echo "Then follow README.md to convert to Ollama."
echo ""
echo "You now have a complete, ready-to-run continued-pretraining project 🔥"