import re
import csv

input_file = '/Users/mac/workspace/analise_dialetos/saida_tucano'
output_file = '/Users/mac/workspace/analise_dialetos/datasets/análise/tucano_analysis.csv'

with open(input_file, 'r', encoding='utf-8') as f:
    content = f.read()

# Split by terms
blocks = re.split(r'--- AVALIANDO TERMO \d+/93: ', content)

results = []

for block in blocks[1:]:
    # Extract Termo
    match_termo = re.search(r"^'([^']+)' ---", block)
    if not match_termo: continue
    termo = match_termo.group(1).strip()
    
    # Extract Significado de Referência
    match_sig = re.search(r"Significado de Referência:\s*(.*?)\n", block)
    significado = match_sig.group(1).strip() if match_sig else ""
    
    # Extract Exemplo de Referência
    match_ex = re.search(r"Exemplo de Referência:\s*(.*?)\n", block)
    exemplo = match_ex.group(1).strip() if match_ex else ""
    
    # Extract Resposta LLM
    match_resp = re.search(r"--- Resposta de Tucano.*?---\n(.*?)\n-{60}", block, re.DOTALL)
    resposta = match_resp.group(1).strip() if match_resp else ""
    
    # Try to parse the response into parts
    sig_llm = ""
    ex_llm = ""
    sent_llm = ""
    
    if "2. Novo exemplo" in resposta or "2." in resposta or "Novo exemplo" in resposta:
        parts_1 = re.split(r'(?i)(?:2\.\s*Novo exemplo|2\.\s*Nova frase|Novo exemplo):', resposta, maxsplit=1)
        sig_llm = parts_1[0].strip()
        if len(parts_1) > 1:
            rest_1 = parts_1[1]
            parts_2 = re.split(r'(?i)(?:3\.\s*Análise de sentimento|3\.\s*Análise de sentimentos|3\.\s*Sentimento|Análise de sentimento):', rest_1, maxsplit=1)
            ex_llm = parts_2[0].strip()
            if len(parts_2) > 1:
                sent_llm = parts_2[1].strip()
            else:
                sent_llm = ""
        else:
            ex_llm = resposta
    else:
        sig_llm = resposta
        
    # Clean up line breaks and semicolons to not break the CSV
    def clean_text(text):
        if not text: return ""
        text = text.replace('\n', ' ').replace('\r', '')
        text = text.replace(';', ',')  # Replaces semicolon to avoid breaking csv separators
        text = text.replace('"', '""') # escape quotes
        return text.strip()
    
    sig_llm = clean_text(sig_llm)
    ex_llm = clean_text(ex_llm)
    sent_llm = clean_text(sent_llm)
    
    # The user manual evaluation for hit/miss will be generated later or they will prompt Gemini. 
    # For now leave empty to avoid confusion, or 'A avaliar'
    acerto = ""
    
    results.append({
        'termo': clean_text(termo),
        'significado': clean_text(significado),
        'exemplo': clean_text(exemplo),
        'significado_llm': sig_llm,
        'exemplo_llm': ex_llm,
        'sentimento_llm': sent_llm,
        'acerto_significado': acerto
    })

# Write to CSV
with open(output_file, 'w', encoding='utf-8', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=['termo', 'significado', 'exemplo', 'significado_llm', 'exemplo_llm', 'sentimento_llm', 'acerto_significado'], delimiter=';')
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print(f"Extraction complete! Saved to {output_file}")
print(f"Extracted {len(results)} terms.")
