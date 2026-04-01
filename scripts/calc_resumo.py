import csv

csv_path = "/Users/mac/workspace/analise_dialetos/datasets/análise/tucano_analysis.csv"
output_path = "/Users/mac/workspace/analise_dialetos/datasets/análise/resumo_performance_tucano.txt"

sim = 0
nao = 0
parcial = 0
total = 0

with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f, delimiter=';')
    for row in reader:
        acerto = row.get('acerto_significado', '').strip().lower()
        if acerto == 'sim':
            sim += 1
        elif acerto == 'não' or acerto == 'nao':
            nao += 1
        elif acerto == 'parcial':
            parcial += 1
        total += 1

if total == 0:
    print("Nenhum termo encontrado.")
    exit()

def pct(val):
    return f"{(val / total) * 100:.1f}%"

resumo = f"""==================================================
 Resumo da Performance do Modelo de Linguagem
==================================================

Modelo: Tucano-2b4-Instruct

Total de Termos Avaliados: {total}

--------------------------------------------------

*   **Acertos Totais (Sim):**
    *   Quantidade: {sim}
    *   Percentual: {pct(sim)}

*   **Erros Totais (Não):**
    *   Quantidade: {nao}
    *   Percentual: {pct(nao)}

*   **Acertos Parciais (Parcial):**
    *   Quantidade: {parcial}
    *   Percentual: {pct(parcial)}

==================================================
"""

with open(output_path, 'w', encoding='utf-8') as f:
    f.write(resumo)

print(f"Resumo gerado com sucesso em: {output_path}")
