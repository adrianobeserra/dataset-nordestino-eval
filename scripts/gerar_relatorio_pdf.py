import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF

def gerar_grafico_barras():
    """Gera e salva o gráfico de barras comparativo."""
    modelos = ['Gemini Flash', 'Grok', 'Llama 3.2']
    acertos = [93.5, 83.9, 14.0]
    erros = [5.4, 12.9, 80.6]
    parciais = [1.1, 3.2, 5.4]

    x = np.arange(len(modelos))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 7))

    rects1 = ax.bar(x - width, acertos, width, label='Acertos Totais (Sim)', color='#4CAF50')
    rects2 = ax.bar(x, erros, width, label='Erros Totais (Não)', color='#F44336')
    rects3 = ax.bar(x + width, parciais, width, label='Acertos Parciais', color='#FFC107')

    ax.set_ylabel('Percentual (%)', fontsize=12)
    ax.set_title('Comparativo de Performance dos Modelos de LLM em Dialeto Nordestino', fontsize=16, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(modelos, fontsize=12)
    ax.legend(fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    plt.savefig('comparativo_performance.png', dpi=300)
    plt.close(fig)
    print("Gráfico de barras 'comparativo_performance.png' gerado.")

def gerar_grafico_pizza():
    """Gera e salva o gráfico de pizza com as taxas de acerto."""
    modelos = ['Gemini Flash', 'Grok', 'Llama 3.2']
    taxas_acerto = [93.5, 83.9, 14.0]
    cores = ['#4CAF50', '#2196F3', '#F44336']
    explode = (0.1, 0, 0)

    fig, ax = plt.subplots(figsize=(10, 7))

    wedges, texts, autotexts = ax.pie(taxas_acerto,
                                      explode=explode,
                                      labels=modelos,
                                      colors=cores,
                                      autopct='%1.1f%%',
                                      startangle=140,
                                      wedgeprops={'edgecolor': 'white'},
                                      textprops={'fontsize': 12})

    ax.set_title('Taxa de Acerto Total por Modelo', fontsize=16, pad=20)
    ax.axis('equal')
    plt.setp(autotexts, size=12, weight="bold", color="white")
    
    fig.tight_layout()
    plt.savefig('taxa_acerto_pizza.png', dpi=300)
    plt.close(fig)
    print("Gráfico de pizza 'taxa_acerto_pizza.png' gerado.")


class PDF(FPDF):
    def header(self):
        self.set_font('DejaVu', 'B', 12)
        self.cell(0, 10, 'Relatório de Análise de Performance de LLMs', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('DejaVu', 'I', 8)
        self.cell(0, 10, f'Página {self.page_no()}', 0, 0, 'C')

def criar_pdf_relatorio():
    """Cria o relatório em PDF com texto e gráficos."""
    # 1. Gerar as imagens dos gráficos
    gerar_grafico_barras()
    gerar_grafico_pizza()

    # 2. Configurar o PDF
    pdf = PDF()
    pdf.add_font('DejaVu', '', 'DejaVuSans.ttf', uni=True)
    pdf.add_font('DejaVu', 'B', 'DejaVuSans-Bold.ttf', uni=True)
    pdf.add_font('DejaVu', 'I', 'DejaVuSans-Oblique.ttf', uni=True)
    pdf.add_page()

    # 3. Ler e processar o conteúdo do Markdown
    with open('relatorio_analise_dialetos.md', 'r', encoding='utf-8') as f:
        markdown_text = f.read()

    # Dividir o markdown em seções para inserir os gráficos
    partes = markdown_text.split("## 4. Comparativo Visual")
    parte1 = partes[0]
    
    parte_restante = partes[1].split("```python")
    parte2 = parte_restante[0] # Texto entre o título e o bloco de código
    
    parte_final = parte_restante[1].split("```")[1] # Pega o texto depois do bloco de código

    # 4. Escrever no PDF
    pdf.set_font('DejaVu', '', 11)
    
    # Escreve a primeira parte do relatório
    pdf.write_markdown(parte1)

    # Escreve o título da seção 4 e insere o gráfico de barras
    pdf.write_markdown("## 4. Comparativo Visual\n")
    pdf.image('comparativo_performance.png', x=pdf.get_x() + 15, w=180)
    pdf.ln(10)

    # Adiciona o gráfico de pizza como um complemento visual
    pdf.write_markdown("### Taxa de Acerto Total (Visão Proporcional)\n")
    pdf.image('taxa_acerto_pizza.png', x=pdf.get_x() + 45, w=120)
    pdf.ln(5)

    # Escreve o resto do relatório
    pdf.write_markdown(parte_final)

    # 5. Salvar o PDF
    pdf.output('Relatorio_Final_Analise_LLMs.pdf')
    print("\nRelatório 'Relatorio_Final_Analise_LLMs.pdf' gerado com sucesso!")

if __name__ == '__main__':
    criar_pdf_relatorio()