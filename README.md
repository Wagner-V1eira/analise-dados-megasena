# Análise de Dados da Mega-Sena com IA & Machine Learning

Este projeto é uma ferramenta completa de análise estatística, ciência de dados e Machine Learning para os sorteios da Mega-Sena. Ele processa automaticamente a planilha oficial de resultados da Caixa, sincroniza novos concursos diretamente via **API da Caixa**, aplica técnicas exploratórias, agrupamento (**K-Means**), regras de associação (**Apriori**), validação estatística (**Qui-Quadrado**) e **Backtesting histórico completo**, além de integrar a Inteligência Artificial do Google (**Gemini**) com saída estruturada e auditoria automática em Python.

## 🚀 Funcionalidades

- **Limpeza Automática de Dados**: Lê a planilha oficial `megasena.xlsx`, filtra apenas as 8 colunas essenciais (`Concurso`, `Data do Sorteio` e `Bola1` a `Bola6`), remove linhas inválidas/duplicadas e gera automaticamente o `megasena.csv` limpo sempre que a planilha for atualizada.
- **Atualização Online via API da Caixa**: Consulta a API oficial das Loterias Caixa (com proteção anti-cache e sondagem direta de concursos subsequentes), baixa automaticamente todos os resultados faltantes desde o último registro local, atualiza o `megasena.csv` e recarrega os dados na memória sem precisar reiniciar o programa.
- **Análise Estatística**: Cálculo de frequência das 60 dezenas, Top 10 mais e menos sorteadas e proporção de pares vs. ímpares.
- **Visualização de Dados**: Gráficos de barras (frequência e atrasos), mapa de calor (heatmap no formato 6x10 do volante), repetência, distribuição de primos/Fibonacci e dispersão de clusters.
- **Análise de Padrões**: Números primos, sequência de Fibonacci, ciclos das dezenas (identificando quais faltam para fechar o ciclo) e repetência entre concursos consecutivos.
- **Machine Learning — Agrupamento (K-Means)**: Agrupa os sorteios históricos em perfis comportamentais com base em soma, pares, primos, Fibonacci e pares consecutivos, com visualização gráfica de dispersão.
- **Machine Learning — Regras de Associação (Apriori)**: Minera pares de dezenas com maior coocorrência histórica ordenados por **Lift** e **Confiança** (sem duplicidades espelhadas).
- **Teste de Aleatoriedade (Qui-Quadrado)**: Aplica o teste $\chi^2$ de aderência (`scipy`) para avaliar matematicamente se a distribuição das dezenas segue uniformidade ou apresenta desvios estatisticamente significativos (`p-value`).
- **Backtesting Histórico Completo**: Simula toda a base histórica passo a passo (após aquecimento inicial de 100 concursos, sem vazamento de dados futuros), comparando o desempenho real de estratégias (*Aleatória*, *Quentes + Equilíbrio 3P/3I* e *Mais Atrasadas*).
- **Integração com IA & Auditoria Automática (Google Gemini + Pydantic)**: Utiliza o SDK oficial `google-genai` (`gemini-3.5-flash-lite`) com **Structured Outputs** (`pydantic`), cruzando estatística clássica + K-Means + Apriori + Qui-Quadrado + Backtesting. Cada palpite gerado pela IA é auditado automaticamente pelo Python (soma, paridade, primos, Fibonacci e repetência) antes da exibição.
- **Análise de Jogo Personalizado**: Permite digitar um jogo de 6 dezenas para receber diagnóstico estatístico completo e avaliação da IA.
- **Interface Interativa**: Menu completo no terminal com 17 opções de navegação.

## 🛠️ Tecnologias Utilizadas

- **Dados, API e Visualização**: `pandas`, `numpy`, `requests`, `matplotlib`, `seaborn`, `openpyxl`, `tabulate`, `rich`
- **Estatística e Machine Learning**: `scipy` (Teste Qui-Quadrado), `scikit-learn` (K-Means, StandardScaler) e `mlxtend` (Apriori, Association Rules)
- **Inteligência Artificial e Validação**: `google-genai`, `pydantic` e `python-dotenv`

## 📋 Pré-requisitos

- Python 3.10 ou superior instalado.
- Uma conta no Google para gerar a chave da API do Gemini (plano gratuito disponível).

## 🔧 Instalação

Siga os passos abaixo para configurar o ambiente de desenvolvimento.

### 1. Clonar o Repositório

```bash
git clone [https://github.com/Wagner-V1eira/analise-dados-megasena.git](https://github.com/Wagner-V1eira/analise-dados-megasena.git)
cd analise-dados-megasena
```

### 2. Criar um Ambiente Virtual

É recomendável usar um ambiente virtual para isolar as dependências do projeto.

**No Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**No Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Instalar Dependências

Com o ambiente virtual ativado, instale as bibliotecas necessárias:

```bash
pip install -r requirements.txt
```

## 🔑 Configuração da API (Google AI Studio)

Para utilizar as funcionalidades de IA, você precisará de uma chave de API do Google Gemini.

### Passo a Passo para Obter a Chave:

1. Acesse o [Google AI Studio](https://aistudio.google.com/).
2. Faça login com sua conta do Google.
3. Clique no botão **"Get API key"** (ou "Criar chave de API").
4. Clique em **"Create API key"** e copie a chave gerada (ela começa com `AIza...`).

### Configurando o Projeto:

1. Na pasta raiz do projeto, renomeie ou copie o arquivo `.env.example` para `.env`.
2. Abra o arquivo `.env` e substitua pelo valor da sua chave:

```env
GOOGLE_API_KEY=Sua_Chave_Secreta_Aqui
```

> **Nota:** O arquivo `.env` contém informações sensíveis e **não deve** ser compartilhado ou enviado para o GitHub. Ele já está listado no `.gitignore`.

## ▶️ Como Executar

1. Baixe a planilha oficial de resultados da Mega-Sena no site da Caixa e salve na pasta do projeto como `megasena.xlsx` (ou utilize o `megasena.csv` já limpo).
2. Com o ambiente virtual ativado, execute:

```bash
python3 mega.py
```

- **Atualização via API (Recomendado):** Com o programa aberto, basta escolher a **opção 16** no menu para baixar automaticamente todos os concursos novos direto da Caixa e recarregar as análises na hora.
- **Atualização via Excel:** Caso substitua o `megasena.xlsx` por uma versão mais recente, o script também detecta a alteração automaticamente e recria o `megasena.csv` limpo antes de abrir o menu.

## 📂 Estrutura do Projeto

- `mega.py`: Código-fonte principal da aplicação.
- `megasena.xlsx`: Planilha oficial da Caixa (entrada inicial para limpeza automática).
- `megasena.csv`: Base de dados limpa com as 8 colunas essenciais (gerada e atualizada automaticamente).
- `requirements.txt`: Lista de dependências do Python.
- `.env.example`: Modelo de configuração das variáveis de ambiente.
- `.env`: Arquivo local com sua chave de API (não versionado).
- `.gitignore`: Arquivos e pastas ignorados pelo Git.
- `README.md`: Documentação do projeto.

> **Aviso:** Este projeto tem fins puramente educacionais e de estudo em Ciência de Dados e Machine Learning. Loterias são eventos aleatórios e análises estatísticas não garantem premiação. Jogue conscientemente.