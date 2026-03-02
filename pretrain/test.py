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
