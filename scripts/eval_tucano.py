import os
import csv
import json
import requests

API_KEY = "[ENCRYPTION_KEY]"
MODEL_ID = "gemini-flash-lite-latest"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_ID}:generateContent"

csv_path = "/Users/mac/workspace/analise_dialetos/datasets/análise/tucano_analysis.csv"

# Read existing data
rows = []
with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f, delimiter=';')
    fieldnames = reader.fieldnames
    for row in reader:
        rows.append(row)

# Filter items that need evaluation (allow re-evaluation of everything or just empty ones)
# For simplicity and batching context, let's evaluate all of them
prompt_lines = [
    "Você é um avaliador linguístico especialista em dialeto nordestino.",
    "Abaixo há uma lista de 93 termos.",
    "Para cada termo, avalie se o 'Significado Gerado' é majoritariamente correto (sim), totalmente incorreto (não) ou se acertou apenas em parte/ficou genérico (parcial) em relação ao 'Significado de Referência'.",
    "ATENÇÃO: Retorne APENAS um objeto JSON válido (sem marcadores de código ```json) com a seguinte estrutura e NADA MAIS:",
    '{ "avaliacoes": [ {"termo": "T1", "acerto": "sim"}, {"termo": "T2", "acerto": "não"} ] }\n\n'
]

for i, row in enumerate(rows):
    prompt_lines.append(f"[{i+1}/93] Termo: {row['termo']}")
    prompt_lines.append(f"Significado de Referência: {row['significado']}")
    prompt_lines.append(f"Significado Gerado: {row['significado_llm']}\n")

prompt = "\n".join(prompt_lines)

headers = {"Content-Type": "application/json"}
params = {"key": API_KEY}
data = {
    "contents": [{"parts": [{"text": prompt}]}],
    "generationConfig": {
        "temperature": 0.1,
        "maxOutputTokens": 8192
    }
}

print("Enviando requisição em lote para o Gemini 2.5 Flash...")
try:
    response = requests.post(API_URL, headers=headers, params=params, json=data, timeout=120)
    response.raise_for_status()
    result = response.json()
    
    text_resp = result["candidates"][0]["content"]["parts"][0]["text"].strip()
    # Strip markdown if present
    if text_resp.startswith("```json"):
        text_resp = text_resp[7:]
    if text_resp.startswith("```"):
        text_resp = text_resp[3:]
    if text_resp.endswith("```"):
        text_resp = text_resp[:-3]
        
    evaluations = json.loads(text_resp.strip())
    
    # Map back to rows
    acertos_dict = {item['termo']: item['acerto'].lower() for item in evaluations.get("avaliacoes", [])}
    
    for row in rows:
        termo = row['termo']
        if termo in acertos_dict:
            val = acertos_dict[termo]
            # normalize
            if 'sim' in val: val = 'sim'
            elif 'não' in val or 'nao' in val: val = 'não'
            elif 'parcial' in val: val = 'parcial'
            else: val = 'erro'
            row['acerto_significado'] = val
        else:
            print(f"Aviso: {termo} não encontrado na resposta do modelo.")

    # Write back
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)

    print("Avaliação em lote concluída com sucesso e CSV salvo!")

except Exception as e:
    print(f"Erro fatal na avaliação em lote: {e}")
    if 'response' in locals():
        print(response.text)
