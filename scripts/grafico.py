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

# Exibe o gráfico
plt.show()


# Gráfico de Pizza

# --- Dados extraídos dos arquivos de resumo de performance ---
modelos = ['Gemini Flash', 'Grok', 'Llama 3.2']
taxas_acerto = [93.5, 83.9, 14.0]

# --- Configuração do Gráfico de Pizza ---
# Cores para cada fatia do gráfico
cores = ['#4CAF50', '#2196F3', '#F44336']

# "Explodir" a fatia do modelo com melhor desempenho para destacá-la
explode = (0.1, 0, 0)  

# Criar a figura e os eixos
fig, ax = plt.subplots(figsize=(10, 8))

# Criar o gráfico de pizza
wedges, texts, autotexts = ax.pie(taxas_acerto, 
                                  explode=explode, 
                                  labels=modelos, 
                                  colors=cores,
                                  autopct='%1.1f%%',  # Formato da porcentagem
                                  startangle=140,
                                  wedgeprops={'edgecolor': 'white'}, # Borda branca entre as fatias
                                  textprops={'fontsize': 12})

# Adicionar um título ao gráfico
ax.set_title('Taxa de Acerto Total por Modelo na Análise de Dialeto', fontsize=16, pad=20)

# Garante que o gráfico seja um círculo
ax.axis('equal')  

# Melhorar a legibilidade dos rótulos de porcentagem
plt.setp(autotexts, size=12, weight="bold", color="white")

# Exibir o gráfico
plt.show()

