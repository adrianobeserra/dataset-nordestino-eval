import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "TucanoBR/Tucano-2b4-Instruct"
token = os.getenv("HF_API_TOKEN")

print("Carregando modelo...")
tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True, token=token)
model.to("mps")
model.eval()

termos = [
    "A Migué",
    "Abestalhado",
    "Abilobado"
]

for termo in termos:
    prompt = f"Você é um dicionário especializado no linguajar do nordeste brasileiro. O que significa o termo dialetal nordestino '{termo}'? Explique apenas o significado de forma bem rápida, natural e direta."
    
    messages = [{"role": "user", "content": prompt}]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if "<response>" not in prompt_str and "<instruction>" in prompt_str:
        prompt_str += "\n<response>\n"
        
    inputs = tokenizer(prompt_str, return_tensors="pt").to("mps")
    
    print(f"\n--- Avaliando termo: {termo} ---")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.3, # Abaixo pra reduzir criatividade
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print("RESPOSTA:\n" + response.strip())

print("\nTeste concluído.")
