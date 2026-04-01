# Análise de Performance de LLMs em Dialeto Nordestino
**dataset-nordestino-eval** - Mecanismo de avaliação automatizada de LLMs em contexto de variaçoes regionais e dialetos.

Este repositório contém os dados, scripts de avaliação e os resultados da análise comparativa de performance de Modelos de Linguagem de Grande Escala (LLMs) focada no dialeto nordestino brasileiro. 

Os modelos analisados incluem:
- **Google Gemini Flash**
- **Grok (xAI)**
- **meta-llama/Llama-3.2-1B-Instruct**
- **Tucano**

## Estrutura do Projeto

- `data/`: Contém os arquivos do corpus e do dataset (`corpus_nordestino_final.csv`, `dataset_nordestino.json`).
- `datasets/`: Scripts e recursos das métricas de avaliação.
- `scripts/`: Scripts em Python que realizam as avaliações com as APIs dos modelos, parseamento das respostas, cálculos de métricas, plotagem de gráficos e a geração do relatório final em PDF.
- `docs/`: Relatórios e sumários contendo os resultados consolidados em Markdown, RTF e PDF (ex: `relatorio_analise_dialetos.md`).
- `results/`: Resultados brutos (`raw_outputs`), consolidados em formato CSV (`csvs_analise`, `resumos_performance`) e as plotagens de gráficos de comparação de performance.

## Instalação e Organização

Para instalar as dependências utilizadas neste repositório:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
