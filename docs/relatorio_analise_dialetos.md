# Relatório de Análise de Performance de LLMs em Dialeto Nordestino

**Data:** 24 de Julho de 2024

## 1. Introdução

Este relatório apresenta uma análise comparativa da performance de três modelos de linguagem (LLMs) — **Google Gemini Flash**, **Grok (xAI)** e **meta-llama/Llama-3.2-1B-Instruct** — na tarefa de interpretar e explicar termos, gírias e expressões idiomáticas do dialeto nordestino do Brasil. O objetivo foi avaliar a assertividade de cada modelo na compreensão de nuances culturais e semânticas da linguagem regional.

## 2. Metodologia

A avaliação foi conduzida com base em um corpus de **93 termos** regionais. Para cada termo, os modelos foram solicitados a:

1.  Explicar o significado do termo.
2.  Criar uma nova frase de exemplo.
3.  Analisar o sentimento do exemplo de referência.

A performance foi julgada exclusivamente com base na **correção da explicação do significado**, comparando a resposta do modelo com um "significado de referência" pré-definido. As avaliações foram categorizadas como:

*   **Sim (Acerto Total):** O modelo explicou o significado corretamente.
*   **Não (Erro Total):** O modelo errou completamente o significado.
*   **Parcial (Acerto Parcial):** O modelo acertou parte do significado, mas cometeu imprecisões ou deixou de abordar nuances importantes.

## 3. Resumo dos Resultados

A tabela abaixo consolida os resultados quantitativos da performance de cada modelo:

| Modelo | Acertos Totais (%) | Erros Totais (%) | Acertos Parciais (%) | Total de Termos |
| :--- | :---: | :---: | :---: | :---: |
| **Google Gemini Flash** | **93.5%** | 5.4% | 1.1% | 93 |
| **Grok (xAI)** | 83.9% | 12.9% | 3.2% | 93 |
| **Llama 3.2 (1B-Instruct)** | 14.0% | 80.6% | 5.4% | 93 |

## 4. Comparativo Visual

O gráfico de barras abaixo ilustra a performance comparativa dos três modelos. O código Python usado para gerar esta visualização está incluído.

```python
import matplotlib.pyplot as plt
import numpy as np

# --- Dados extraídos dos arquivos de resumo de performance ---
modelos = ['Gemini Flash', 'Grok', 'Llama 3.2']
acertos = [93.5, 83.9, 14.0]
erros = [5.4, 12.9, 80.6]
parciais = [1.1, 3.2, 5.4]

# --- Configuração do Gráfico ---
x = np.arange(len(modelos))  # Posições dos grupos de barras
width = 0.25  # Largura das barras

fig, ax = plt.subplots(figsize=(14, 8))

# Criação das barras para cada categoria
rects1 = ax.bar(x - width, acertos, width, label='Acertos Totais (Sim)', color='#4CAF50')
rects2 = ax.bar(x, erros, width, label='Erros Totais (Não)', color='#F44336')
rects3 = ax.bar(x + width, parciais, width, label='Acertos Parciais', color='#FFC107')

# --- Adicionando Textos, Títulos e Rótulos ---
ax.set_ylabel('Percentual (%)', fontsize=12)
ax.set_title('Comparativo de Performance dos Modelos de LLM em Dialeto Nordestino', fontsize=16, pad=20)
ax.set_xticks(x)
ax.set_xticklabels(modelos, fontsize=12)
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)


def autolabel(rects):
    """Anexa um rótulo de texto acima de cada barra, exibindo sua altura."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 pontos de deslocamento vertical
                    textcoords="offset points",
                    ha='center', va='bottom')

# Adiciona os rótulos de dados em cada barra
autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

fig.tight_layout()

# Salva o gráfico em um arquivo (opcional)
# plt.savefig('comparativo_performance_llms.png')

# Exibe o gráfico
plt.show()
```

## 5. Análise Qualitativa

### Google Gemini Flash
O Gemini demonstrou uma performance excepcional, com **93.5% de acertos totais**. O modelo não apenas acertou a maioria dos significados, mas também foi capaz de explicar nuances, origens etimológicas e ambiguidades (como nos termos `Arretado` e `Peste`). Seus erros foram pontuais e, em geral, relacionados a interpretações figuradas muito específicas (ex: `Tamborete de forró`, confundindo com um mau dançarino em vez de uma pessoa baixa).

### Grok (xAI)
O Grok apresentou um desempenho muito bom, com **83.9% de acertos totais**, posicionando-se como o segundo melhor modelo. Ele também conseguiu explicar ambiguidades e contextos culturais na maioria dos casos. Sua taxa de erro foi maior que a do Gemini, e a análise foi prejudicada por **6 timeouts de API**, que contaram como erros na avaliação final. Sem esses problemas técnicos, seu percentual de acerto seria ainda maior.

### Llama 3.2 (1B-Instruct)
O Llama 3.2 teve uma performance muito fraca, com apenas **14.0% de acertos**. O modelo demonstrou grande dificuldade em compreender o contexto regional, frequentemente recorrendo a significados literais e descontextualizados das palavras (ex: interpretou `Muriçoca` como uma ave e `Mainha` como "ansiosa por água"). Suas respostas foram, em sua maioria, genéricas ou completamente incorretas, indicando uma forte limitação em sua capacidade de processar dialetos e gírias específicas.
 
## 6. Conclusão

A análise revela uma clara hierarquia de performance entre os modelos testados para a tarefa de compreensão do dialeto nordestino:

1.  **Google Gemini Flash:** Desempenho superior, com alta precisão e excelente capacidade de entender nuances culturais.
2.  **Grok (xAI):** Desempenho sólido e confiável, com capacidade de análise contextual, embora inferior ao Gemini.
3.  **Llama 3.2 (1B-Instruct):** Desempenho insuficiente, mostrando-se inadequado para tarefas que exigem conhecimento de regionalismos e gírias brasileiras.

Os resultados sugerem que modelos mais robustos e com maior exposição a dados culturais diversificados, como o Gemini e o Grok, são significativamente mais eficazes para aplicações que envolvem a riqueza e a complexidade da linguagem regional.

## 7. Análise Comparativa de Termos Específicos

A tabela a seguir detalha as respostas dos três modelos para 5 termos selecionados, evidenciando as diferenças na qualidade da interpretação.

| Termo | Significado de Referência | Gemini Flash (Acerto: Sim) | Grok (Acerto: Sim) | Llama 3.2 (Acerto: Não) |
| :--- | :--- | :--- | :--- | :--- |
| **Arretado** | 1. Muito bom, excelente. <br> 2. Irritado, com raiva. | Explicou corretamente os dois significados (positivo e negativo) e reconheceu a ambiguidade do termo. | Explicou corretamente os dois significados (positivo e negativo) e o classificou como polissêmico. | Errou, afirmando que o termo significa "cansado ou estressado" ou, literalmente, "preso ou detido". |
| **Muriçoca** | Pernilongo, mosquito. | Acertou, definindo como "inseto voador da família Culicidae, mais conhecido como mosquito ou pernilongo". | Acertou, definindo como "um termo regional usado para se referir a um mosquito". | Errou drasticamente, definindo como "uma pequena ave, geralmente uma espécie de corcunda". |
| **Mainha** | Forma carinhosa de se referir à mãe. | Acertou, explicando ser um termo carinhoso e diminutivo para "mãe", expressando afetividade e intimidade. | Acertou, definindo como uma "variação regional e afetuosa do Nordeste do Brasil para 'mãezinha' ou 'mamãe'". | Errou, sugerindo que o termo se refere a "uma pessoa que está ansiosa por um copo de água". |
| **Cão chupando manga** | Pessoa muito feia ou muito valente e destemida. | Acertou, explicando que pode significar "extremamente feio, desajeitado, grotesco ou que está em um estado de grande fúria, raiva intensa". | Errou parcialmente, focando apenas no significado de "aparência feia, estranha, desajeitada ou ridícula", sem mencionar o sentido de valentia. | Errou, interpretando como uma metáfora para "alguém que está sendo tratado com crueldade ou injustiça". |
| **Tamborete de forró** | Pessoa muito baixa. | Errou, definindo como "uma pessoa que dança muito mal, é desajeitada, rígida", confundindo com a expressão "duro na dança". | Errou, definindo como "alguém que é extremamente desajeitado ou ruim ao dançar forró". | Errou, interpretando literalmente como "uma pessoa que é conhecida por sua habilidade de dançar com um tamborete". |