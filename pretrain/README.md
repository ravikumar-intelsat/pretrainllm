# My Company Gemma-2B Pretrained Model

## What this does
- Continued pretraining (DAPT) on YOUR data only
- Knowledge is baked into the model weights (no RAG at runtime)
- Perfect for stable company policies, glossary, architecture, etc.

## Quick Start
1. `pip install -r requirements.txt`
2. `huggingface-cli login`   ← (required for Gemma)
3. Put all your declarative .txt files inside `data/company_data/`
   (Example: policy.txt, architecture.txt, glossary.txt)
4. `python train.py`
5. `python test.py`  ← test it!

## For Ollama (after training)
```bash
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
```

You now have a private, fully internalized company LLM! 🎉
