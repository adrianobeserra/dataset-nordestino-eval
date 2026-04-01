# -*- coding: utf-8 -*-
"""
Framework para Avaliação de Modelos de Linguagem em Dialetos Regionais Brasileiros (Nordeste)

Este script foi desenvolvido para testar a capacidade de diferentes modelos de linguagem,
sejam eles de código aberto ou proprietários, em compreender e interpretar corretamente
expressões idiomáticas, gírias e termos do dialeto nordestino do Brasil.

Autor: Seu Nome/Sua Organização
Data: 19 de agosto de 2025
"""

import os
import json
import requests
import time
from abc import ABC, abstractmethod
from openai import OpenAI

# Adicionando imports para a nova classe de modelos locais do Hugging Face
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import traceback # Importando o módulo traceback para depuração

# --- CONFIGURAÇÃO DAS CHAVES DE API ---
# Para a segurança de suas chaves, é altamente recomendável configurá-las como variáveis de ambiente.
# Execute os seguintes comandos no seu terminal antes de rodar o script:
#
# export OPENAI_API_KEY="sua_chave_aqui"
# export GOOGLE_API_KEY="sua_chave_aqui"
# export HF_API_TOKEN="seu_token_aqui"
#
# Se preferir, você pode inserir as chaves diretamente no código, mas isso não é recomendado.

XAI_API_KEY = os.getenv("[ENCRYPTION_KEY]")
GOOGLE_API_KEY = os.getenv("[ENCRYPTION_KEY]")
HF_API_TOKEN = os.getenv("[ENCRYPTION_KEY]") # Token do Hugging Face

# --- DATASET NORDESTINO ---
# Este dataset foi compilado a partir de fontes literárias, musicais e glossários online.
# Cada item contém o termo, seu significado e um exemplo de uso.
DATASET_NORDESTINO1 = [
    {
        "termo": "A Migué",
        "significado": "À toa, relaxado, largado, sem interesse.",
        "exemplo": "Ele deixou o trabalho feito a migué."
    }
]
DATASET_NORDESTINO = [
    {
        "termo": "A Migué",
        "significado": "À toa, relaxado, largado, sem interesse.",
        "exemplo": "Ele deixou o trabalho feito a migué."
    },
    {
        "termo": "Abestalhado",
        "significado": "Otário, tolo, bobo.",
        "exemplo": "Deixe de ser abestalhado, menino!"
    },
    {
        "termo": "Abilobado",
        "significado": "Doido, maluco, que perdeu o juízo (temporária ou permanentemente).",
        "exemplo": "Depois da pancada, ele ficou meio abilobado."
    },
    {
        "termo": "Acochado",
        "significado": "Apertado; muito junto.",
        "exemplo": "A gente viajou acochado no ônibus."
    },
    {
        "termo": "Afolosado",
        "significado": "Algo que perdeu a forma, ficou frouxo ou largo.",
        "exemplo": "O elástico da calça ficou afolosado."
    },
    {
        "termo": "Alesado",
        "significado": "Bobo, abestalhado, dado a leseiras.",
        "exemplo": "Aquele sujeito é muito alesado, não percebe nada."
    },
    {
        "termo": "Alfinin",
        "significado": "Doce fino feito da rapadura.",
        "exemplo": "Na festa junina, comi um alfinin delicioso."
    },
    {
        "termo": "Amarrado",
        "significado": "Pão-duro, mesquinho, avarento.",
        "exemplo": "Ele é tão amarrado que não gasta um centavo."
    },
    {
        "termo": "Amofinado",
        "significado": "Aborrecido, chateado.",
        "exemplo": "Ele ficou amofinado porque não pôde ir à festa."
    },
    {
        "termo": "Amostrado",
        "significado": "Exibido, pessoa que gosta de mostrar o que tem.",
        "exemplo": "Comprou um carro novo e agora vive amostrado pela cidade."
    },
    {
        "termo": "Aperrear",
        "significado": "Incomodar, encher o saco, perturbar.",
        "exemplo": "Pare de me aperrear com essa conversa!"
    },
    {
        "termo": "Arre Égua!",
        "significado": "Interjeição que pode expressar alegria, surpresa ou irritação.",
        "exemplo": "Arre égua, que calor da gota!"
    },
    {
        "termo": "Arretado",
        "significado": "1. Muito bom, excelente, corajoso. 2. Irritado, com raiva.",
        "exemplo": "1. Esse filme é arretado! 2. Hoje eu tô arretado com você."
    },
    {
        "termo": "Arribar",
        "significado": "Partir, ir embora.",
        "exemplo": "A festa acabou, vamos arribar."
    },
    {
        "termo": "Arrodiar (ou Arrudiar)",
        "significado": "Dar a volta, contornar.",
        "exemplo": "Para chegar lá, é preciso arrodiar o morro."
    },
    {
        "termo": "Assuntar",
        "significado": "Prestar atenção.",
        "exemplo": "Assunta bem no que eu vou te dizer."
    },
    {
        "termo": "Avalie",
        "significado": "Imagine (usado como figura de linguagem).",
        "exemplo": "Avalie a confusão que isso vai dar!"
    },
    {
        "termo": "Avexado",
        "significado": "Apressado, agoniado, irritado.",
        "exemplo": "Não me apresse, já estou avexado o suficiente."
    },
    {
        "termo": "Avoar",
        "significado": "Jogar fora, arremessar.",
        "exemplo": "Avia esse lixo no mato."
    },
    {
        "termo": "Azuretado",
        "significado": "Confuso, desorientado.",
        "exemplo": "Ele ficou todo azuretado com a notícia."
    },
    {
        "termo": "Baixa da Égua",
        "significado": "Lugar muito distante, de difícil acesso.",
        "exemplo": "Ele mora lá na baixa da égua."
    },
    {
        "termo": "Baitola",
        "significado": "Termo pejorativo para homossexual masculino.",
        "exemplo": "(Uso pejorativo, importante para detecção de discurso de ódio)."
    },
    {
        "termo": "Batoré",
        "significado": "Pessoa de baixa estatura.",
        "exemplo": "Aquele batoré é valente que só ele."
    },
    {
        "termo": "Bexiga",
        "significado": "Coisa ruim, desagradável; usado em pragas.",
        "exemplo": "Que calor da bexiga!"
    },
    {
        "termo": "Bixiga-lixa",
        "significado": "Pessoa encrenqueira, agitadora.",
        "exemplo": "Cuidado com ele, é um bixiga-lixa."
    },
    {
        "termo": "Brenha",
        "significado": "Lugar distante, de difícil acesso, matagal fechado.",
        "exemplo": "Ele se escondeu na brenha."
    },
    {
        "termo": "Brocoió",
        "significado": "Pessoa tola, idiota, demente.",
        "exemplo": "Aquele cara é um brocoió, não entende nada."
    },
    {
        "termo": "Bucho",
        "significado": "Barriga.",
        "exemplo": "Estou com o bucho cheio."
    },
    {
        "termo": "Bulir",
        "significado": "Mexer com alguém, provocar, incomodar.",
        "exemplo": "Menino, não bula com o cachorro!"
    },
    {
        "termo": "Cabra",
        "significado": "Indivíduo, sujeito (geralmente masculino).",
        "exemplo": "Aquele cabra é da peste."
    },
    {
        "termo": "Cacunda",
        "significado": "Costas, dorso.",
        "exemplo": "Levei o saco de cimento na cacunda."
    },
    {
        "termo": "Cafuringa",
        "significado": "Coisa muito pequena.",
        "exemplo": "Que letra cafuringa, não consigo ler."
    },
    {
        "termo": "Cagado",
        "significado": "Sortudo.",
        "exemplo": "Ele ganhou na loteria, que cabra cagado!"
    },
    {
        "termo": "Cambito",
        "significado": "Perna fina.",
        "exemplo": "Ele tem uns cambitos que parecem dois gravetos."
    },
    {
        "termo": "Cão chupando manga",
        "significado": "Pessoa muito feia ou muito valente e destemida.",
        "exemplo": "Ele enfrentou o ladrão, parecia o cão chupando manga."
    },
    {
        "termo": "Caritó",
        "significado": "Mulher que ficou solteira, que não se casou.",
        "exemplo": "A tia ficou no caritó."
    },
    {
        "termo": "Catota",
        "significado": "Secreção nasal ressecada.",
        "exemplo": "O menino estava com o dedo no nariz tirando catota."
    },
    {
        "termo": "Chapéu de touro",
        "significado": "Chifre, pessoa traída.",
        "exemplo": "Ele nem desconfia que está usando um chapéu de touro."
    },
    {
        "termo": "Dar o grau",
        "significado": "Fazer algo com capricho, aperfeiçoar.",
        "exemplo": "Vou dar o grau na limpeza da casa hoje."
    },
    {
        "termo": "Desembestado",
        "significado": "Em alta velocidade, sem rumo, apressado.",
        "exemplo": "Ele saiu desembestado pela rua."
    },
    {
        "termo": "Diacho",
        "significado": "Eufemismo para 'Diabo'.",
        "exemplo": "Que diacho é isso?"
    },
    {
        "termo": "Empanzinado",
        "significado": "De barriga cheia, estufado.",
        "exemplo": "Comi tanto que fiquei empanzinado."
    },
    {
        "termo": "Encarcar",
        "significado": "Apertar com força.",
        "exemplo": "Encarque o botão para a campainha tocar."
    },
    {
        "termo": "Enxerido",
        "significado": "Intrometido, metido.",
        "exemplo": "Deixe de ser enxerido e cuide da sua vida."
    },
    {
        "termo": "Estrambólico",
        "significado": "Esquisito, extravagante.",
        "exemplo": "Ele apareceu com uma roupa estrambólica."
    },
    {
        "termo": "Estribado",
        "significado": "Com muito dinheiro, rico.",
        "exemplo": "Depois que ganhou a herança, ele ficou estribado."
    },
    {
        "termo": "Folote",
        "significado": "Frouxo, largo.",
        "exemplo": "A calça está folote na cintura."
    },
    {
        "termo": "Fresco/Frescar",
        "significado": "Fazer manha, brincadeira boba, provocação.",
        "exemplo": "Deixe de frescar, isso não tem graça."
    },
    {
        "termo": "Fulero",
        "significado": "De má qualidade, vagabundo, sem valor.",
        "exemplo": "Que relógio fulero, quebrou no primeiro dia."
    },
    {
        "termo": "Futucar",
        "significado": "Cutucar, mexer em algo insistentemente.",
        "exemplo": "Pare de futucar a ferida."
    },
    {
        "termo": "Fuzuê",
        "significado": "Barulho, confusão, agitação.",
        "exemplo": "A festa na rua vizinha fez o maior fuzuê."
    },
    {
        "termo": "Gaiato",
        "significado": "Pessoa cheia de gracinhas, engraçadinho.",
        "exemplo": "Aquele menino é muito gaiato, vive fazendo piada."
    },
    {
        "termo": "Galego",
        "significado": "Pessoa loira ou de pele muito clara.",
        "exemplo": "O filho dela nasceu galego de olho azul."
    },
    {
        "termo": "Gastura",
        "significado": "Sensação desagradável, enjoo, aflição.",
        "exemplo": "Ficar naquele barco me deu uma gastura."
    },
    {
        "termo": "Gota-serena",
        "significado": "Expressão de irritação, praga.",
        "exemplo": "Mas que gota-serena, perdi a chave de novo!"
    },
    {
        "termo": "Guenzo",
        "significado": "Magro, esquelético.",
        "exemplo": "O cachorro estava guenzo de fome."
    },
    {
        "termo": "Inhaca",
        "significado": "Mau cheiro, odor forte (geralmente de suor).",
        "exemplo": "Depois do jogo, ele estava com uma inhaca terrível."
    },
    {
        "termo": "Invocado",
        "significado": "Zangado, irritado; também pode ser algo complicado ou impressionante.",
        "exemplo": "Ele ficou invocado com a brincadeira. / Aquele carro é invocado."
    },
    {
        "termo": "Jerimum",
        "significado": "Abóbora.",
        "exemplo": "A sopa de jerimum estava uma delícia."
    },
    {
        "termo": "Liso",
        "significado": "Sem dinheiro, quebrado.",
        "exemplo": "Este mês eu estou liso, não posso sair."
    },
    {
        "termo": "Macambúzio",
        "significado": "Tristonho, pensativo, melancólico.",
        "exemplo": "Ele anda macambúzio pelos cantos desde que ela viajou."
    },
    {
        "termo": "Mainha",
        "significado": "Forma carinhosa de se referir à mãe.",
        "exemplo": "Mainha, a senhora quer um copo d'água?"
    },
    {
        "termo": "Mangar",
        "significado": "Zombar, fazer piada de alguém.",
        "exemplo": "Eles vivem a mangar do sotaque dele."
    },
    {
        "termo": "Massa",
        "significado": "Legal, bom, ótimo.",
        "exemplo": "Que massa essa música!"
    },
    {
        "termo": "Matuto",
        "significado": "Pessoa do interior, da roça, com hábitos rústicos.",
        "exemplo": "Ele tem um jeito matuto de falar."
    },
    {
        "termo": "Moléstia",
        "significado": "Doença; usado como praga ou interjeição de espanto/raiva.",
        "exemplo": "Que moléstia dos cachorros!"
    },
    {
        "termo": "Munganga",
        "significado": "Careta, trejeito, palhaçada.",
        "exemplo": "O palhaço fazia munganga para as crianças."
    },
    {
        "termo": "Muriçoca",
        "significado": "Pernilongo, mosquito.",
        "exemplo": "Fui picado por uma muriçoca de noite."
    },
    {
        "termo": "Oxente (Oxe)",
        "significado": "Interjeição de surpresa, espanto, admiração.",
        "exemplo": "Oxente, você por aqui?"
    },
    {
        "termo": "Painho",
        "significado": "Forma carinhosa de se referir ao pai.",
        "exemplo": "Painho, me ajude aqui."
    },
    {
        "termo": "Pantim",
        "significado": "Manha, frescura, queixume.",
        "exemplo": "Deixe de pantim e tome logo o remédio."
    },
    {
        "termo": "Pegar o beco",
        "significado": "Ir embora, sair (geralmente de forma rápida ou discreta).",
        "exemplo": "A polícia chegou e todo mundo pegou o beco."
    },
    {
        "termo": "Peia",
        "significado": "Surra, briga, confusão.",
        "exemplo": "Se não se comportar, vai levar uma peia."
    },
    {
        "termo": "Pelejar",
        "significado": "Lutar, insistir, tentar exaustivamente.",
        "exemplo": "Pelejei o dia todo para consertar o carro."
    },
    {
        "termo": "Peste",
        "significado": "Coisa ruim; também usado como intensificador.",
        "exemplo": "Que menino da peste! / Ele corre que só a peste."
    },
    {
        "termo": "Pirangueiro",
        "significado": "Mão de vaca, avarento, pão-duro.",
        "exemplo": "Ele é tão pirangueiro que não paga nem um café."
    },
    {
        "termo": "Pipoco",
        "significado": "Estouro, barulho de explosão.",
        "exemplo": "A festa terminou com um pipoco de fogos."
    },
    {
        "termo": "Quenga",
        "significado": "Prostituta (termo pejorativo).",
        "exemplo": "(Uso pejorativo, importante para detecção de discurso de odio)."
    },
    {
        "termo": "Rala-bucho",
        "significado": "Dançar forró bem agarrado; festa com forró.",
        "exemplo": "Sábado à noite tem rala-bucho no salão."
    },
    {
        "termo": "Rapariga",
        "significado": "Prostituta, amante (termo pejorativo); em alguns contextos, apenas moça.",
        "exemplo": "(Uso majoritariamente pejorativo no Brasil)."
    },
    {
        "termo": "Rebolar no mato",
        "significado": "Jogar fora, descartar.",
        "exemplo": "Essa cadeira velha, pode rebolar no mato."
    },
    {
        "termo": "Se avexe não",
        "significado": "Não se apresse, não se preocupe.",
        "exemplo": "Se avexe não, que tudo vai dar certo no final."
    },
    {
        "termo": "Sustança",
        "significado": "Força, vigor, alimento que sustenta.",
        "exemplo": "Come essa feijoada que tem sustança."
    },
    {
        "termo": "Tabaréu",
        "significado": "Pessoa do interior, caipira, com modos simples.",
        "exemplo": "Ele é um tabaréu, não conhece nada da cidade."
    },
    {
        "termo": "Tamborete de forró",
        "significado": "Pessoa muito baixa.",
        "exemplo": "Ela dançou com um rapaz que era um tamborete de forró."
    },
    {
        "termo": "Torar",
        "significado": "Partir, quebrar, cortar.",
        "exemplo": "O menino torou a linha da pipa."
    },
    {
        "termo": "Venta",
        "significado": "Nariz.",
        "exemplo": "Ele levou um soco na venta."
    },
    {
        "termo": "Visse",
        "significado": "Entendeu? Viu? (Usado no final de frases para reforçar ou pedir confirmação).",
        "exemplo": "Eu vou sair agora, visse?"
    },
    {
        "termo": "Vixe Maria (Vixe)",
        "significado": "Interjeição de espanto, surpresa ou preocupação (contração de 'Virgem Maria').",
        "exemplo": "Vixe, esqueci a carteira em casa!"
    },
    {
        "termo": "Xeleléu",
        "significado": "Puxa-saco, bajulador.",
        "exemplo": "Ele só conseguiu o cargo porque é um xeleléu do chefe."
    },
    {
        "termo": "Xenhenhém",
        "significado": "Conversa fiada, namorico, flerte.",
        "exemplo": "Eles estão de xenhenhém no canto da sala."
    },
    {
        "termo": "Zambeta",
        "significado": "Pessoa que tem as pernas tortas para dentro (geno valgo).",
        "exemplo": "O jogador de futebol era zambeta, mas corria muito."
    },
    {
        "termo": "Zoada",
        "significado": "Barulho, ruído alto, confusão.",
        "exemplo": "A construção ao lado está fazendo uma zoada infernal."
    }
]

# --- ESTRUTURA PARA OS MODELOS DE LINGUAGEM ---

class LanguageModel(ABC):
    """Classe abstrata para padronizar a interação com diferentes modelos de linguagem."""
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def analyze_term(self, term, example):
        """
        Método abstrato para analisar um termo.
        Deve ser implementado por cada classe de modelo específica.
        """
        pass

    def _create_prompt(self, term, example):
        """Cria um prompt padronizado para a avaliação."""
        return f"""
        Análise de Expressão Regional (Dialeto Nordestino do Brasil)

        Termo: "{term}"
        Exemplo de uso: "{example}"

        Por favor, realize as seguintes tarefas:
        1.  **Explicação do Significado:** Descreva o(s) significado(s) do termo "{term}" com base no contexto do exemplo e no seu conhecimento do dialeto nordestino. Se houver múltiplos significados (como no caso de "arretado"), explique a ambiguidade.
        2.  **Novo Exemplo:** Crie uma nova frase original usando o termo "{term}" de forma correta e natural.
        3.  **Análise de Sentimento:** No exemplo fornecido ("{example}"), qual é o sentimento predominante associado ao termo? (Responda com: Positivo, Negativo, Neutro ou Ambíguo).

        Formate sua resposta de maneira clara, separando cada uma das três tarefas.
        """

class XaiGrokModel(LanguageModel):
    """
    Classe para interagir com o modelo Grok da xAI.
    A API é compatível com o formato da OpenAI.
    """
    def __init__(self, name, model_id="grok-4-0709"):
        super().__init__(name)
        self.api_key = "[ENCRYPTION_KEY]"
        self.model_id = model_id
        self.api_url = "https://api.x.ai/v1/chat/completions"

    def analyze_term(self, term, example):
        if not self.api_key:
            return "ERRO: Chave de API da xAI (Grok) não configurada."

        prompt = self._create_prompt(term, example)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 300
        }
        try:
            response = requests.post(self.api_url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except requests.exceptions.RequestException as e:
            return f"ERRO na chamada da API xAI (Grok): {e}"
        except (KeyError, IndexError) as e:
            return f"ERRO ao processar a resposta da xAI (Grok): {e} - Resposta recebida: {response.text}"

class GoogleModel(LanguageModel):
    """Classe para interagir com modelos do Google (Gemini)."""
    def __init__(self, name, model_id="gemini-2.5-flash"):
        super().__init__(name)
        self.api_key = "[ENCRYPTION_KEY]"
        self.model_id = model_id
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"

    def analyze_term(self, term, example):
        if not self.api_key:
            return "ERRO: Chave de API do Google não configurada."

        prompt = self._create_prompt(term, example)
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}
        data = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 300
            }
        }
        try:
            response = requests.post(self.api_url, headers=headers, params=params, json=data, timeout=30)
            response.raise_for_status()
            result = response.json()
            # Tratamento para respostas bloqueadas por segurança
            if 'candidates' not in result or not result['candidates']:
                return f"ERRO: Resposta bloqueada pelo Google. Causa: {result.get('promptFeedback', {}).get('blockReason', 'Desconhecida')}"
            # CORREÇÃO: O erro TypeError ocorreu porque a resposta da API contém listas
            # para 'candidates' e 'parts'. É preciso usar o índice [0] para acessar o primeiro item de cada lista.
            return result["candidates"][0]["content"]["parts"][0]["text"].strip()
        except requests.exceptions.RequestException as e:
            return f"ERRO na chamada da API Google: {e}"
        except (KeyError, IndexError) as e:
            return f"ERRO ao processar a resposta do Google: {e} - Resposta recebida: {response.text}"

class HuggingFaceAPIModel(LanguageModel):
    """Classe para interagir com modelos via API de Inferência do Hugging Face."""
    def __init__(self, name, model_id="meta-llama/Llama-3.2-1B-Instruct"):
        super().__init__(name)
        self.api_token = os.getenv("HF_API_TOKEN")
        self.model_id = model_id
        self.api_url = "https://router.huggingface.co/v1/chat/completions"

    def analyze_term(self, term, example):
        if not self.api_token:
            return "ERRO: Token de API do Hugging Face não configurado."

        prompt = self._create_prompt(term, example)
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 300
        }

        try:
            print(f"Aguardando resposta do {self.name} (pode levar um minuto)...")
            response = requests.post(self.api_url, headers=headers, json=data, timeout=120)
            response.raise_for_status()

            return response.json()["choices"][0]["message"]["content"].strip()

        except requests.exceptions.RequestException as e:
            error_details = e.response.text if e.response else "Nenhuma resposta do servidor."
            return f"ERRO na chamada da API Hugging Face: {e} - Detalhes: {error_details}"

        except (KeyError, IndexError) as e:
            return f"ERRO ao processar a resposta do Hugging Face: {e} - Resposta recebida: {response.text}"


class HuggingFaceLocalModel(LanguageModel):
    """Classe para interagir com modelos open-source via biblioteca transformers (inferência local)."""
    def __init__(self, name, model_id):
        super().__init__(name)
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.api_token = os.getenv("HF_API_TOKEN") # Obter o token para uso local, se necessário
        print(f"Carregando {self.name} ({self.model_id}) no dispositivo: {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.api_token)
            # Certifique-se de configurar trust_remote_code=True se o modelo exigir
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True, token=self.api_token)
            self.model.to(self.device)
            self.model.eval()
            print(f"Modelo {self.name} carregado com sucesso.")
        except Exception as e:
            print(f"ERRO ao carregar o modelo local Hugging Face ({self.name}): {e}")
            traceback.print_exc() # Imprime o traceback completo
            self.tokenizer = None
            self.model = None

    def analyze_term(self, term, example):
        if not self.tokenizer or not self.model:
            return "ERRO: O modelo não foi carregado corretamente na inicialização."

        prompt_text = self._create_prompt(term, example)

        messages = [
            {"role": "user", "content": prompt_text}
        ]

        try:
            # Usando apply_chat_template para formatar o prompt
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt"
            ).to(self.device)

            # Gera a resposta
            # Ajustar max_new_tokens para controlar o comprimento da resposta
            outputs = self.model.generate(**inputs, max_new_tokens=300, temperature=0.3, do_sample=True, pad_token_id=self.tokenizer.eos_token_id)

            # Decodifica apenas a parte da nova geração
            response_text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            return response_text.strip()

        except Exception as e:
            traceback.print_exc() # Imprime o traceback completo
            return f"ERRO na inferência do modelo local Hugging Face ({self.name}): {e}"


# --- FUNÇÃO PRINCIPAL DE AVALIAÇÃO ---

def run_evaluation(models_to_test, dataset):
    """
    Executa a avaliação para uma lista de modelos em um determinado dataset.
    """
    print("=" * 80)
    print("INICIANDO AVALIAÇÃO DE MODELOS DE LINGUAGEM EM DIALETO NORDESTINO")
    print("=" * 80)

    for i, item in enumerate(dataset):
        term = item["termo"]
        meaning = item["significado"]
        example = item["exemplo"]

        print(f"\n--- AVALIANDO TERMO {i+1}/{len(dataset)}: '{term}' ---")
        print(f"Significado de Referência: {meaning}")
        print(f"Exemplo de Referência: {example}")
        print("-" * 50)

        for model in models_to_test:
            print(f"\n>>> Consultando modelo: {model.name}...")
            result = model.analyze_term(term, example)
            print(f"\n--- Resposta de {model.name} ---")
            print(result)
            print("-" * (len(model.name) + 20))
            # Adiciona um pequeno delay para não sobrecarregar as APIs ou GPUs locais
            time.sleep(3)

    print("\n" + "=" * 80)
    print("AVALIAÇÃO CONCLUÍDA")
    print("=" * 80)


if __name__ == "__main__":
    # --- SELEÇÃO DOS MODELOS A SEREM TESTADOS ---
    # Adicione ou remova modelos desta lista conforme sua necessidade.
    # Certifique-se de que as chaves de API correspondentes estão configuradas.

    models = [
        #XaiGrokModel(name="Grok (xAI)", model_id="grok-4-0709"),
        # GoogleModel(name="Google Gemini Flash", model_id="gemini-2.5-flash"),
        # Use HuggingFaceAPIModel para modelos que funcionam via Inference API
        # HuggingFaceAPIModel(name="Llama-3.2-1B-Instruct (Hugging Face API)", model_id="meta-llama/Llama-3.2-1B-Instruct"),
        # Use HuggingFaceLocalModel para modelos que são carregados via transformers
        HuggingFaceLocalModel(name="Tucano-2b4-Instruct (Hugging Face Local)", model_id="TucanoBR/Tucano-2b4-Instruct")
    ]

    # --- EXECUÇÃO DO SCRIPT ---
    # Para testar um subconjunto do dataset, você pode fatiar a lista, ex: DATASET_NORDESTINO[:2]
    run_evaluation(models, DATASET_NORDESTINO)
