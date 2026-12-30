import pandas as pd
from google import genai
import os
from dotenv import load_dotenv
from tabulate import tabulate
from rich.console import Console
from rich.markdown import Markdown
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules
import random
from scipy.stats import chisquare
from google.genai import types
from pydantic import BaseModel
import requests
import time

load_dotenv()

PRIMOS = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59}
FIBONACCI = {1, 2, 3, 5, 8, 13, 21, 34, 55}
COLUNAS_BOLAS = [f"Bola{i}" for i in range(1, 7)]

try:
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        client = genai.Client(api_key=api_key)
        TEM_IA = True
    else:
        raise ValueError("Chave de API não encontrada")
except Exception as e:
    client = None
    TEM_IA = False
    print(f"Aviso: Não foi possível configurar a IA ({e}). A IA não será usada.")

def limpar_planilha_excel(caminho_xlsx="megasena.xlsx", caminho_csv="megasena.csv"):
    """Lê a planilha oficial da Caixa, mantém apenas as 8 colunas essenciais e salva o CSV limpo."""
    if not os.path.exists(caminho_xlsx):
        print(f"[AVISO] Planilha '{caminho_xlsx}' não encontrada para limpeza.")
        return False

    try:
        print(f"Limpando dados de '{caminho_xlsx}'...")
        df = pd.read_excel(caminho_xlsx, engine="openpyxl")
        df.columns = df.columns.str.strip()

        # Aceita tanto "Data do Sorteio" quanto "Data Sorteio"
        col_data = next((c for c in ["Data do Sorteio", "Data Sorteio"] if c in df.columns), None)
        colunas_necessarias = ["Concurso"] + ([col_data] if col_data else []) + COLUNAS_BOLAS

        colunas_faltando = [c for c in ["Concurso"] + COLUNAS_BOLAS if c not in df.columns]
        if colunas_faltando or not col_data:
            print(f"[ERRO] Colunas esperadas não encontradas na planilha. Faltando: {colunas_faltando}")
            return False

        df_limpo = df[colunas_necessarias].copy()

        colunas_numericas = ["Concurso"] + COLUNAS_BOLAS
        for col in colunas_numericas:
            df_limpo[col] = pd.to_numeric(df_limpo[col], errors="coerce")

        df_limpo = df_limpo.dropna(subset=colunas_numericas)

        for col in colunas_numericas:
            df_limpo[col] = df_limpo[col].astype(int)

        df_limpo = df_limpo.drop_duplicates(subset=["Concurso"]).sort_values("Concurso")

        df_limpo.to_csv(caminho_csv, index=False, encoding="utf-8-sig")
        print(f"✅ Base limpa salva em '{caminho_csv}' ({len(df_limpo)} concursos).")
        return True
    except Exception as e:
        print(f"Erro ao limpar a planilha Excel: {e}")
        return False

def carregar_dados(caminho_arquivo):
    """Carrega os dados do CSV corretamente."""
    try:
        df = pd.read_csv(caminho_arquivo, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()

        if all(col in df.columns for col in COLUNAS_BOLAS):
            colunas_dezenas = df[COLUNAS_BOLAS].copy()
        else:
            colunas_dezenas = df.iloc[:, 2:8].copy()

        for col in colunas_dezenas.columns:
            colunas_dezenas[col] = pd.to_numeric(colunas_dezenas[col], errors="coerce")

        colunas_dezenas = colunas_dezenas.dropna().reset_index(drop=True)

        todos_numeros = colunas_dezenas.values.flatten()
        todos_numeros = todos_numeros[~pd.isna(todos_numeros)]

        return pd.Series(todos_numeros), colunas_dezenas
    except Exception as e:
        print(f"Erro ao ler arquivo CSV: {e}")
        return None, None

def atualizar_resultados_api(caminho_csv="megasena.csv"):
    """Consulta a API da Caixa (com anti-cache e sondagem direta) e baixa todos os concursos faltantes da Mega-Sena."""
    if not os.path.exists(caminho_csv):
        print(f"⚠️ Arquivo {caminho_csv} não encontrado para atualização.")
        return False

    url_base = "https://servicebus2.caixa.gov.br/portaldeloterias/api/megasena"
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }

    try:
        df = pd.read_csv(caminho_csv)
        col_concurso = df.columns[0]
        col_data = df.columns[1]
        cols_bolas = list(df.columns[2:8])

        def montar_linha(dados):
            dezenas = [int(d) for d in dados["listaDezenas"]]
            linha = {
                col_concurso: int(dados["numero"]),
                col_data: dados["dataApuracao"],
            }
            for col, bola in zip(cols_bolas, dezenas):
                linha[col] = bola
            return linha

        idx_ultimo = df[col_concurso].idxmax()
        ultimo_local = int(df.loc[idx_ultimo, col_concurso])
        data_local = df.loc[idx_ultimo, col_data]

        print(f"\n🔄 Último registro local: Concurso {ultimo_local} ({data_local})")
        print("🌐 Consultando novos resultados da Mega-Sena na Caixa...")

        # 1. Consulta o endpoint geral com parâmetro anti-cache
        resp = requests.get(f"{url_base}?t={int(time.time())}", headers=headers, timeout=10)
        resp.raise_for_status()
        dados_ultimo = resp.json()
        ultimo_caixa = int(dados_ultimo["numero"])

        novas_linhas = []

        # 2. Baixa tudo o que falta até o ultimo_caixa reportado pelo endpoint geral
        if ultimo_caixa > ultimo_local:
            for num in range(ultimo_local + 1, ultimo_caixa + 1):
                if num == ultimo_caixa:
                    dados = dados_ultimo
                else:
                    r = requests.get(f"{url_base}/{num}", headers=headers, timeout=10)
                    r.raise_for_status()
                    dados = r.json()
                    time.sleep(0.3)

                novas_linhas.append(montar_linha(dados))
                print(f"   ✔️ Concurso {num} ({dados['dataApuracao']}) baixado.")

        # 3. Sondagem direta (+1) para furar eventual cache do endpoint geral
        proximo = max(ultimo_local, ultimo_caixa) + 1
        while True:
            r = requests.get(f"{url_base}/{proximo}?t={int(time.time())}", headers=headers, timeout=10)
            if r.status_code != 200:
                break

            dados_extra = r.json()
            if not dados_extra or not dados_extra.get("listaDezenas"):
                break

            novas_linhas.append(montar_linha(dados_extra))
            print(f"   ✔️ Concurso {proximo} ({dados_extra['dataApuracao']}) baixado (sondagem direta).")
            proximo += 1
            time.sleep(0.3)

        if not novas_linhas:
            print(f"✅ Jogos já estão atualizados! Última atualização registrada: Concurso {ultimo_local} em {data_local}.")
            return False

        df_novos = pd.DataFrame(novas_linhas)
        df_atualizado = pd.concat([df, df_novos], ignore_index=True)
        df_atualizado = df_atualizado.drop_duplicates(subset=[col_concurso]).sort_values(col_concurso)
        df_atualizado.to_csv(caminho_csv, index=False)

        ultimo_final = novas_linhas[-1]
        print(f"\n🎉 Jogos atualizados com sucesso! Último registro no CSV: Concurso {ultimo_final[col_concurso]} ({ultimo_final[col_data]}).")
        return True

    except requests.exceptions.RequestException as e:
        print(f"⚠️ Não foi possível conectar à API da Caixa agora: {e}")
        return False
    except Exception as e:
        print(f"⚠️ Erro ao processar atualização automática: {e}")
        return False

def contar_pares_consecutivos(numeros_ordenados):
    """Conta quantos pares de números consecutivos existem no sorteio (ex: 14 e 15)."""
    return sum(
        1 for i in range(len(numeros_ordenados) - 1)
        if numeros_ordenados[i + 1] - numeros_ordenados[i] == 1
    )

def gerar_grafico_frequencia(series_numeros):
    """Gera um gráfico de barras com a frequência de todos os números."""
    contagem = series_numeros.value_counts().sort_index()

    plt.figure(figsize=(15, 6))
    sns.barplot(x=contagem.index.astype(int), y=contagem.values, color="skyblue")
    plt.title("Frequência de Sorteio de Cada Número (01-60)")
    plt.xlabel("Número")
    plt.ylabel("Quantidade de Vezes Sorteado")
    plt.xticks(rotation=90)
    plt.tight_layout()
    print("Abrindo gráfico de frequência... Feche a janela para continuar.")
    plt.show()

def gerar_heatmap(df_dezenas):
    """Gera um heatmap mostrando a frequência dos números em um grid 6x10."""
    matriz = np.zeros((6, 10))

    contagem = df_dezenas.values.flatten()
    contagem = contagem[~pd.isna(contagem)]
    freq = pd.Series(contagem).value_counts()

    for num in range(1, 61):
        if num in freq:
            linha = (num - 1) // 10
            coluna = (num - 1) % 10
            matriz[linha, coluna] = freq[num]

    plt.figure(figsize=(12, 6))
    sns.heatmap(
        matriz,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        xticklabels=range(1, 11),
        yticklabels=range(0, 60, 10)
    )
    plt.title("Mapa de Calor da Frequência dos Números (Volante)")
    plt.xlabel("Unidade (1-10)")
    plt.ylabel("Dezena (00-50)")
    print("Abrindo mapa de calor... Feche a janela para continuar.")
    plt.show()

def calcular_atrasos(df_dezenas):
    """Calcula há quantos sorteios cada número não sai."""
    ultimo_indice = df_dezenas.index[-1]
    atrasos = {}

    for num in range(1, 61):
        ocorrencias = df_dezenas[df_dezenas.isin([num]).any(axis=1)].index

        if len(ocorrencias) > 0:
            ultimo_sorteio = ocorrencias[-1]
            atrasos[num] = ultimo_indice - ultimo_sorteio
        else:
            atrasos[num] = len(df_dezenas)

    return pd.Series(atrasos)

def gerar_grafico_atraso(df_dezenas):
    """Gera um gráfico de barras mostrando o atraso atual de cada número."""
    series_atrasos = calcular_atrasos(df_dezenas)

    plt.figure(figsize=(15, 6))
    sns.barplot(x=series_atrasos.index, y=series_atrasos.values, color="salmon")
    plt.title("Atraso Atual (Há quantos sorteios o número não sai)")
    plt.xlabel("Número")
    plt.ylabel("Sorteios de Atraso")
    plt.xticks(rotation=90)
    plt.tight_layout()
    print("Abrindo gráfico de atrasos... Feche a janela para continuar.")
    plt.show()

def analisar_ciclo(df_dezenas):
    """Analisa o ciclo atual das dezenas."""
    todos_numeros = set(range(1, 61))
    numeros_sorteados_ciclo = set()
    ciclo_atual = 1
    inicio_ciclo_idx = 0

    for index, row in df_dezenas.iterrows():
        numeros_sorteio = set(row.dropna().astype(int))
        numeros_sorteados_ciclo.update(numeros_sorteio)

        if numeros_sorteados_ciclo == todos_numeros:
            ciclo_atual += 1
            numeros_sorteados_ciclo = set()
            inicio_ciclo_idx = index + 1

    faltam_sair = todos_numeros - numeros_sorteados_ciclo
    tamanho_ciclo_atual = len(df_dezenas) - inicio_ciclo_idx

    return ciclo_atual, tamanho_ciclo_atual, sorted(list(faltam_sair))

def analisar_repetencia(df_dezenas):
    """Analisa a repetência de números do concurso anterior."""
    repeticoes = []

    for i in range(1, len(df_dezenas)):
        anterior = set(df_dezenas.iloc[i - 1].dropna().astype(int))
        atual = set(df_dezenas.iloc[i].dropna().astype(int))
        repeticoes.append(len(atual.intersection(anterior)))

    return pd.Series(repeticoes).value_counts().sort_index()

def gerar_grafico_repetencia(df_dezenas):
    """Gera gráfico de repetência."""
    freq_repetencia = analisar_repetencia(df_dezenas)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=freq_repetencia.index, y=freq_repetencia.values, color="mediumpurple")
    plt.title("Frequência de Números Repetidos do Concurso Anterior")
    plt.xlabel("Quantidade de Números Repetidos")
    plt.ylabel("Quantidade de Sorteios")

    total = freq_repetencia.sum()
    for i, v in enumerate(freq_repetencia.values):
        plt.text(i, v + (total * 0.01), f"{(v / total) * 100:.1f}%", ha="center")

    print("Abrindo gráfico de repetência... Feche a janela para continuar.")
    plt.show()

def analisar_primos_fibonacci(df_dezenas):
    """Analisa a frequência de números primos e Fibonacci."""
    qtd_primos = []
    qtd_fibonacci = []

    for _, row in df_dezenas.iterrows():
        numeros = set(row.dropna().astype(int))
        qtd_primos.append(len(numeros.intersection(PRIMOS)))
        qtd_fibonacci.append(len(numeros.intersection(FIBONACCI)))

    return (
        pd.Series(qtd_primos).value_counts().sort_index(),
        pd.Series(qtd_fibonacci).value_counts().sort_index()
    )

def gerar_grafico_primos_fibonacci(df_dezenas):
    """Gera gráficos para Primos e Fibonacci."""
    freq_primos, freq_fib = analisar_primos_fibonacci(df_dezenas)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.barplot(x=freq_primos.index, y=freq_primos.values, ax=axes[0], color="orange")
    axes[0].set_title("Frequência de Números Primos por Sorteio")
    axes[0].set_xlabel("Quantidade de Primos")
    axes[0].set_ylabel("Sorteios")

    total_p = freq_primos.sum()
    for i, v in enumerate(freq_primos.values):
        axes[0].text(i, v + (total_p * 0.01), f"{(v / total_p) * 100:.1f}%", ha="center")

    sns.barplot(x=freq_fib.index, y=freq_fib.values, ax=axes[1], color="green")
    axes[1].set_title("Frequência de Números Fibonacci por Sorteio")
    axes[1].set_xlabel("Quantidade de Fibonacci")
    axes[1].set_ylabel("Sorteios")

    total_f = freq_fib.sum()
    for i, v in enumerate(freq_fib.values):
        axes[1].text(i, v + (total_f * 0.01), f"{(v / total_f) * 100:.1f}%", ha="center")

    plt.tight_layout()
    print("Abrindo gráficos de Primos e Fibonacci... Feche a janela para continuar.")
    plt.show()

def obter_resumo_kmeans(df_dezenas, n_clusters=4):
    """Treina K-Means nos sorteios e retorna DataFrame de features, resumo e cluster do último jogo."""
    features = []
    for _, row in df_dezenas.iterrows():
        numeros = sorted(row.dropna().astype(int).tolist())
        features.append([
            sum(numeros),
            sum(1 for n in numeros if n % 2 == 0),
            len(set(numeros).intersection(PRIMOS)),
            len(set(numeros).intersection(FIBONACCI)),
            contar_pares_consecutivos(numeros)
        ])

    df_feat = pd.DataFrame(
        features,
        columns=["Soma", "Pares", "Primos", "Fibonacci", "Consecutivos"]
    )
    X_scaled = StandardScaler().fit_transform(df_feat)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_feat["Cluster"] = kmeans.fit_predict(X_scaled)

    resumo = df_feat.groupby("Cluster").agg(
        Jogos=("Soma", "count"),
        Soma_Media=("Soma", "mean"),
        Pares_Medio=("Pares", "mean"),
        Primos_Medio=("Primos", "mean"),
        Fib_Medio=("Fibonacci", "mean"),
        Consec_Medio=("Consecutivos", "mean")
    ).round(2)

    ultimo_cluster = int(df_feat["Cluster"].iloc[-1])
    return df_feat, resumo, ultimo_cluster

def analisar_clusters_kmeans(df_dezenas, n_clusters=4):
    """Agrupa os sorteios históricos em perfis comportamentais usando K-Means."""
    print(f"\n--- ANÁLISE DE AGRUPAMENTO (K-MEANS com {n_clusters} clusters) ---")
    print("Extraindo características dos sorteios e treinando o modelo...")

    df_feat, resumo, ultimo_cluster = obter_resumo_kmeans(df_dezenas, n_clusters=n_clusters)

    resumo_exibicao = resumo.reset_index()
    total_jogos = len(df_feat)
    resumo_exibicao["% Histórico"] = (
        (resumo_exibicao["Jogos"] / total_jogos * 100).round(1).astype(str) + "%"
    )

    print("\nPerfil médio de cada Cluster:")
    print(tabulate(resumo_exibicao, headers="keys", tablefmt="fancy_grid", showindex=False))
    print(f"\n📌 O último sorteio registrado pertence ao Cluster {ultimo_cluster}.")

    ver_grafico = input("\nDeseja visualizar o gráfico de dispersão dos clusters (Soma x Pares)? (s/n): ").strip().lower()
    if ver_grafico == "s":
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            data=df_feat,
            x="Soma",
            y="Pares",
            hue="Cluster",
            palette="viridis",
            alpha=0.7
        )
        plt.title(f"Agrupamento de Sorteios da Mega-Sena (K-Means - {n_clusters} Clusters)")
        plt.xlabel("Soma das Dezenas")
        plt.ylabel("Quantidade de Números Pares")
        plt.legend(title="Cluster")
        plt.tight_layout()
        print("Abrindo gráfico de clusters... Feche a janela para continuar.")
        plt.show()

def obter_regras_apriori(df_dezenas, min_support=0.01, top_n=10):
    """Calcula e retorna as top N regras de associação únicas do histórico da Mega-Sena."""
    matriz_binaria = pd.DataFrame(
        False,
        index=df_dezenas.index,
        columns=[f"{n:02d}" for n in range(1, 61)]
    )

    for idx, row in df_dezenas.iterrows():
        for num in row.dropna().astype(int):
            matriz_binaria.at[idx, f"{num:02d}"] = True

    conjuntos_frequentes = apriori(
        matriz_binaria,
        min_support=min_support,
        use_colnames=True,
        max_len=2
    )

    if conjuntos_frequentes.empty:
        return pd.DataFrame()

    regras = association_rules(conjuntos_frequentes, metric="confidence", min_threshold=0.10)
    if regras.empty:
        return pd.DataFrame()

    regras = regras.sort_values(by=["lift", "confidence"], ascending=False)
    regras["combinacao"] = regras.apply(
        lambda r: frozenset(r["antecedents"]).union(r["consequents"]), axis=1
    )
    regras = regras.drop_duplicates(subset=["combinacao"]).drop(columns=["combinacao"])

    return regras.head(top_n)

def analisar_associacao_apriori(df_dezenas, min_support=0.01, top_n=15):
    """Exibe os pares de dezenas que mais saem juntos usando Apriori."""
    print("\n--- REGRAS DE ASSOCIAÇÃO (ALGORITMO APRIORI) ---")
    print("Montando matriz binária dos sorteios e minerando associações...")

    regras = obter_regras_apriori(df_dezenas, min_support=min_support, top_n=top_n)

    if regras.empty:
        print("Nenhuma regra de associação encontrada com os parâmetros atuais.")
        return

    tabela = []
    for _, row in regras.iterrows():
        se_saiu = ", ".join(sorted(list(row["antecedents"])))
        tende_sair = ", ".join(sorted(list(row["consequents"])))
        suporte = f"{row['support'] * 100:.2f}%"
        confianca = f"{row['confidence'] * 100:.1f}%"
        lift = f"{row['lift']:.3f}"
        tabela.append([se_saiu, "➜", tende_sair, suporte, confianca, lift])

    print(f"\nTop {len(tabela)} Associações Mais Fortes (ordenadas por Lift):")
    print(tabulate(
        tabela,
        headers=["Se saiu", "", "Saiu junto", "Suporte", "Confiança", "Lift"],
        tablefmt="fancy_grid"
    ))
    print("\n💡 Leitura rápida: na Mega-Sena o Lift esperado ao acaso é ~0.847; valores acima de 1.0 indicam pares com forte coocorrência histórica.")

def calcular_qui_quadrado(series_numeros):
    """Calcula as métricas do teste Qui-Quadrado de uniformidade."""
    contagem = series_numeros.value_counts().reindex(range(1, 61), fill_value=0)
    total_bolas = int(contagem.sum())
    esperado = total_bolas / 60
    estatistica, p_valor = chisquare(f_obs=contagem.values, f_exp=[esperado] * 60)

    return {
        "total_bolas": total_bolas,
        "esperado": round(float(esperado), 2),
        "mais_sorteado": (int(contagem.idxmax()), int(contagem.max())),
        "menos_sorteado": (int(contagem.idxmin()), int(contagem.min())),
        "chi2": round(float(estatistica), 4),
        "p_value": round(float(p_valor), 4),
    }


def testar_aleatoriedade_qui_quadrado(series_numeros):
    """Exibe o teste Qui-Quadrado de aderência para verificar se os sorteios seguem distribuição uniforme."""
    print("\n--- TESTE ESTATÍSTICO DE ALEATORIEDADE (QUI-QUADRADO) ---")

    res = calcular_qui_quadrado(series_numeros)
    mais_num, mais_qtd = res["mais_sorteado"]
    menos_num, menos_qtd = res["menos_sorteado"]

    tabela = [
        ["Total de bolas sorteadas", res["total_bolas"]],
        ["Frequência esperada por dezena", f"{res['esperado']:.2f}"],
        ["Dezena mais sorteada", f"{mais_num:02d} ({mais_qtd}x)"],
        ["Dezena menos sorteada", f"{menos_num:02d} ({menos_qtd}x)"],
        ["Estatística Qui-Quadrado (χ²)", f"{res['chi2']:.4f}"],
        ["p-value", f"{res['p_value']:.4f}"],
    ]
    print(tabulate(tabela, headers=["Métrica", "Resultado"], tablefmt="fancy_grid"))

    if res["p_value"] > 0.05:
        print("\n✅ Conclusão (α = 0.05): Não há evidência estatística de vício.")
        print("   As diferenças entre dezenas 'quentes' e 'frias' estão dentro do esperado pelo acaso.")
    else:
        print("\n⚠️ Conclusão (α = 0.05): Há desvio estatisticamente significativo em relação à uniformidade.")


def _rodar_simulacao_backtesting(df_dezenas, warmup=100):
    """Executa a simulação incremental em toda a base após o warmup e retorna as métricas."""
    total_linhas = len(df_dezenas)
    if total_linhas <= warmup:
        return 0, {}

    rng = random.Random(42)
    freq = {n: 0 for n in range(1, 61)}
    ultima_aparicao = {n: -1 for n in range(1, 61)}

    for i in range(warmup):
        for num in df_dezenas.iloc[i].dropna().astype(int):
            freq[num] += 1
            ultima_aparicao[num] = i

    estrategias = {
        "Aleatória (Controle)": {"acertos": [], "quadras": 0, "quinas": 0, "senas": 0},
        "Quentes + Equilíbrio (3P/3I)": {"acertos": [], "quadras": 0, "quinas": 0, "senas": 0},
        "Mais Atrasadas (Regressão)": {"acertos": [], "quadras": 0, "quinas": 0, "senas": 0},
    }

    for i in range(warmup, total_linhas):
        resultado_real = set(df_dezenas.iloc[i].dropna().astype(int))

        jogo_aleatorio = set(rng.sample(range(1, 61), 6))

        ordenados_freq = sorted(freq.keys(), key=lambda n: freq[n], reverse=True)
        top_pares = [n for n in ordenados_freq if n % 2 == 0][:12]
        top_impares = [n for n in ordenados_freq if n % 2 != 0][:12]
        jogo_quentes = set(rng.sample(top_pares, 3) + rng.sample(top_impares, 3))

        atrasos_atuais = {
            n: (i - 1 - ultima_aparicao[n]) if ultima_aparicao[n] != -1 else i
            for n in range(1, 61)
        }
        top_atrasadas = sorted(atrasos_atuais.keys(), key=lambda n: atrasos_atuais[n], reverse=True)[:12]
        jogo_atrasadas = set(rng.sample(top_atrasadas, 6))

        jogos = {
            "Aleatória (Controle)": jogo_aleatorio,
            "Quentes + Equilíbrio (3P/3I)": jogo_quentes,
            "Mais Atrasadas (Regressão)": jogo_atrasadas,
        }

        for nome, jogo in jogos.items():
            acertos = len(jogo.intersection(resultado_real))
            estrategias[nome]["acertos"].append(acertos)
            if acertos == 4:
                estrategias[nome]["quadras"] += 1
            elif acertos == 5:
                estrategias[nome]["quinas"] += 1
            elif acertos == 6:
                estrategias[nome]["senas"] += 1

        for num in resultado_real:
            freq[num] += 1
            ultima_aparicao[num] = i

    return total_linhas - warmup, estrategias


def executar_backtesting(df_dezenas, warmup=100):
    """Exibe o resultado do backtesting histórico completo."""
    qtd_simulados, estrategias = _rodar_simulacao_backtesting(df_dezenas, warmup=warmup)
    if qtd_simulados == 0:
        print("Base histórica insuficiente para executar o backtesting.")
        return

    print(f"\n--- BACKTESTING HISTÓRICO COMPLETO ({qtd_simulados} CONCURSOS) ---")
    print(f"Usando os {warmup} primeiros sorteios como base inicial e simulando o restante passo a passo...")

    tabela = []
    for nome, dados in estrategias.items():
        tabela.append([
            nome,
            f"{np.mean(dados['acertos']):.4f}",
            max(dados["acertos"]),
            dados["quadras"],
            dados["quinas"],
            dados["senas"],
        ])

    print(f"\nResultado comparativo em {qtd_simulados} concursos simulados:")
    print(tabulate(
        tabela,
        headers=["Estratégia", "Média Acertos", "Máx Acertos", "Quadras", "Quinas", "Senas"],
        tablefmt="fancy_grid"
    ))

def analise_estatistica(series_numeros):
    """Gera estatísticas matemáticas."""
    contagem = series_numeros.value_counts()

    media_geral = series_numeros.mean()
    media_soma = media_geral * 6

    stats = {
        "total_jogos": len(series_numeros) / 6,
        "frequencia": contagem,
        "pares": series_numeros[series_numeros % 2 == 0].count(),
        "impares": series_numeros[series_numeros % 2 != 0].count(),
        "top_10_detalhado": contagem.nlargest(10).to_dict(),
        "bottom_10_detalhado": contagem.nsmallest(10).to_dict(),
        "media_soma": media_soma
    }
    return stats

class PalpiteMega(BaseModel):
    tipo: str
    dezenas: list[int]
    justificativa: str

class RespostaGeminiMega(BaseModel):
    palpites: list[PalpiteMega]

def consultar_gemini(stats, df_dezenas, series_numeros):
    """Envia os dados estatísticos, Machine Learning e validações para a IA analisar e audita os palpites."""
    if not TEM_IA:
        print("\n[ERRO] Configure a chave de API no arquivo .env para usar esta função.")
        return

    print("\n--- Analisando dados com Gemini (Estatística + ML + Qui-Quadrado + Backtesting)... ---")

    ciclo_atual, _, faltam_no_ciclo = analisar_ciclo(df_dezenas)

    repetencia_stats = analisar_repetencia(df_dezenas)
    moda_repetencia = repetencia_stats.idxmax()

    series_atrasos = calcular_atrasos(df_dezenas)
    top_10_atrasados = series_atrasos.nlargest(10).to_dict()

    freq_primos, freq_fib = analisar_primos_fibonacci(df_dezenas)
    moda_primos = freq_primos.idxmax()
    moda_fib = freq_fib.idxmax()

    _, resumo_clusters_df, ultimo_cluster = obter_resumo_kmeans(df_dezenas)
    resumo_clusters = resumo_clusters_df.to_dict(orient="index")

    regras_apriori = obter_regras_apriori(df_dezenas, top_n=8)
    top_associacoes = [
        f"{sorted(list(r['antecedents']))} -> {sorted(list(r['consequents']))} (Conf: {r['confidence']*100:.1f}%, Lift: {r['lift']:.3f})"
        for _, r in regras_apriori.iterrows()
    ]

    res_chi2 = calcular_qui_quadrado(series_numeros)
    resumo_chi2 = {"chi2": res_chi2["chi2"], "p_value": res_chi2["p_value"]}

    qtd_sim, dados_bt = _rodar_simulacao_backtesting(df_dezenas)
    resumo_backtest = {
        nome: {
            "media_acertos": round(float(np.mean(d["acertos"])), 4),
            "quadras": d["quadras"],
        }
        for nome, d in dados_bt.items()
    }

    prompt = f"""
    Você é um cientista de dados sênior, especialista em análise de probabilidades e estatística de loterias.
    Sua tarefa é realizar uma análise completa dos resultados históricos da Mega-Sena.

    **DADOS ESTATÍSTICOS COMPLETOS:**

1. **FREQUÊNCIA:**
  - Top 10 "Quentes" (Mais saíram): {stats['top_10_detalhado']}
  - Top 10 "Frios" (Menos saíram): {stats['bottom_10_detalhado']}

2. **ATRASOS (IMPORTANTE):**
  - Os 10 números mais atrasados atualmente (há quantos sorteios não saem): {top_10_atrasados}

3. **CICLO DAS DEZENAS:**
  - Estamos no ciclo {ciclo_atual}.
  - Faltam sair estes números para fechar o ciclo: {faltam_no_ciclo}.

4. **ESTRUTURA DO JOGO (PADRÕES):**
  - Pares/Ímpares: {stats['pares']} pares e {stats['impares']} ímpares no histórico total.
  - Soma das Dezenas (Média): {stats['media_soma']:.2f}
  - Repetência (Do concurso anterior): O padrão mais comum é repetir {moda_repetencia} número(s).
  - Primos: O padrão mais comum é ter {moda_primos} número(s) primo(s) por jogo.
  - Fibonacci: O padrão mais comum é ter {moda_fib} número(s) Fibonacci por jogo.

5. **MACHINE LEARNING (K-MEANS E APRIORI):**
  - Perfis de Clusters (K-Means): {resumo_clusters}
  - O último sorteio pertenceu ao Cluster {ultimo_cluster}.
  - Top Associações de Dezenas (Apriori): {top_associacoes}

6. **VALIDAÇÃO ESTATÍSTICA E BACKTESTING ({qtd_sim} concursos simulados):**
  - Teste Qui-Quadrado (Uniformidade): {resumo_chi2}
  - Desempenho histórico das estratégias no Backtesting: {resumo_backtest}
  - Use esses dados para manter rigor estatístico nas justificativas (sem prometer certeza matemática ou "pressão obrigatória" de sorteio).

    **TAREFA DE ANÁLISE E SUGESTÃO:**

    Com base nesses dados (incluindo os clusters do K-Means e as associações do Apriori), gere 3 palpites estratégicos de exatamente 6 dezenas únicas entre 1 e 60 (em ordem crescente):

1. **Palpite Técnico (O "Jogo Perfeito"):**
  - Deve respeitar rigorosamente os padrões de Primos ({moda_primos}), Fibonacci ({moda_fib}), Repetência ({moda_repetencia}) e alinhar-se a um dos clusters mais frequentes do K-Means.
  - Deve equilibrar Pares/Ímpares.

2. **Palpite de "Quebra de Ciclo/Atraso":**
  - Dê prioridade aos números que faltam no ciclo: {faltam_no_ciclo}.
  - Se precisar completar, use os números mais atrasados da lista: {list(top_10_atrasados.keys())}.

3. **Palpite Equilibrado (Quentes + Atrasados + Apriori):**
  - Uma mistura inteligente entre os números mais frequentes (quentes), os atrasados e pelo menos um par forte identificado pelo Apriori.

    **SAÍDA ESPERADA:**
  - Para cada um dos 3 palpites, preencha o campo `tipo`, a lista `dezenas` com 6 inteiros únicos em ordem crescente e uma `justificativa` breve e objetiva.
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RespostaGeminiMega,
            ),
        )

        resultado = RespostaGeminiMega.model_validate_json(response.text)
        ultimo_sorteio = set(df_dezenas.iloc[-1].dropna().astype(int))

        print("\n" + "=" * 60)
        print("INSIGHTS DO GEMINI (VALIDADOS AUTOMATICAMENTE PELO PYTHON):")
        print("=" * 60)

        tabela_validada = []
        for p in resultado.palpites:
            dezenas = sorted(list(set(p.dezenas)))
            valido = len(dezenas) == 6 and all(1 <= n <= 60 for n in dezenas)
            soma = sum(dezenas)
            pares = sum(1 for n in dezenas if n % 2 == 0)
            impares = len(dezenas) - pares
            primos = len(set(dezenas).intersection(PRIMOS))
            fib = len(set(dezenas).intersection(FIBONACCI))
            rep = len(set(dezenas).intersection(ultimo_sorteio))

            tabela_validada.append([
                p.tipo,
                " - ".join(f"{n:02d}" for n in dezenas),
                "✅" if valido else "⚠️",
                soma,
                f"{pares}P/{impares}I",
                primos,
                fib,
                rep,
            ])

        print(tabulate(
            tabela_validada,
            headers=["Tipo de Jogo", "Dezenas", "OK", "Soma", "Par/Ímp", "Primos", "Fib", "Rep"],
            tablefmt="fancy_grid"
        ))

        console = Console()
        print("\n🧠 Justificativas da IA:")
        for p in resultado.palpites:
            console.print(Markdown(f"**{p.tipo}:** {p.justificativa}"))

    except Exception as e:
        print(f"Erro na conexão ou validação com Gemini: {e}")

def analisar_jogo_usuario(df_dezenas, stats):
    """Permite que o usuário digite um jogo e a IA analise."""
    if not TEM_IA:
        print("\n[ERRO] Configure a chave de API no arquivo .env para usar esta função.")
        return

    print("\n--- ANÁLISE DE JOGO PERSONALIZADO ---")
    print("Digite as 6 dezenas do seu jogo (separadas por espaço ou vírgula):")
    entrada = input("> ")

    try:
        numeros_usuario = [int(n) for n in entrada.replace(",", " ").split()]
        numeros_usuario = sorted(list(set(numeros_usuario)))

        if len(numeros_usuario) != 6:
            print(f"\n[ERRO] Você digitou {len(numeros_usuario)} números únicos. Por favor, digite exatamente 6 números entre 01 e 60.")
            return

        if any(n < 1 or n > 60 for n in numeros_usuario):
            print("\n[ERRO] Os números devem ser entre 01 e 60.")
            return

    except ValueError:
        print("\n[ERRO] Entrada inválida. Digite apenas números.")
        return

    print("\nCalculando métricas do seu jogo...")

    soma = sum(numeros_usuario)
    pares = len([n for n in numeros_usuario if n % 2 == 0])
    impares = len([n for n in numeros_usuario if n % 2 != 0])

    qtd_primos = len(set(numeros_usuario).intersection(PRIMOS))
    qtd_fibonacci = len(set(numeros_usuario).intersection(FIBONACCI))

    series_atrasos = calcular_atrasos(df_dezenas)
    atrasos_jogo = {n: series_atrasos.get(n, 0) for n in numeros_usuario}

    ciclo_atual, _, faltam_no_ciclo = analisar_ciclo(df_dezenas)
    numeros_do_ciclo = set(numeros_usuario).intersection(set(faltam_no_ciclo))

    ultimo_sorteio = set(df_dezenas.iloc[-1].dropna().astype(int))
    repetidos_ultimo = len(set(numeros_usuario).intersection(ultimo_sorteio))

    freq_total = stats["frequencia"]
    frequencia_jogo = {n: freq_total.get(n, 0) for n in numeros_usuario}

    prompt = f"""
    Você é um especialista em loterias analisando um jogo específico sugerido por um usuário para a Mega-Sena.

    **JOGO DO USUÁRIO:** {numeros_usuario}

    **ANÁLISE TÉCNICA DO JOGO:**
1. **Estrutura Básica:**
  - Soma: {soma} (Média histórica é aprox. 183)
  - Pares: {pares} | Ímpares: {impares} (Equilíbrio ideal é 3/3 ou 4/2)

2. **Padrões Avançados:**
  - Primos: {qtd_primos} (Média histórica: 1 a 2)
  - Fibonacci: {qtd_fibonacci} (Média histórica: 0 a 1)
  - Repetidos do último concurso: {repetidos_ultimo} (Média histórica: 0 a 1)

3. **Status dos Números (Contexto Atual):**
  - Atrasos (há quantos jogos não saem): {atrasos_jogo}
  - Frequência histórica (vezes que já saíram): {frequencia_jogo}
  - Números que fecham o ciclo atual: {list(numeros_do_ciclo)} (Se houver algum, é um ponto forte).

    **SUA TAREFA:**
    Aja como um consultor amigável e sincero. Analise esse jogo:

1. **O que está bom?** (Ex: equilíbrio par/ímpar, uso de números do ciclo, mistura de quentes/frios).
2. **O que é arriscado?** (Ex: soma muito alta/baixa, muitos números seguidos, muitos primos, números muito atrasados que nunca saem).
3. **Veredito:** Dê uma nota de 0 a 10 para esse jogo e uma sugestão rápida de melhoria (ex: "Troque o número X pelo Y para equilibrar a soma").
    """

    print("\n--- Enviando para análise do Gemini... ---")
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        console = Console()
        print("\n" + "=" * 40)
        print(f"ANÁLISE DO JOGO: {numeros_usuario}")
        print("=" * 40)

        md = Markdown(response.text)
        console.print(md)

    except Exception as e:
        print(f"Erro na conexão com Gemini: {e}")

def menu():
    caminho_xlsx = "megasena.xlsx"
    caminho = "megasena.csv"

    precisa_atualizar = (
        os.path.exists(caminho_xlsx) and (
            not os.path.exists(caminho) or
            os.path.getmtime(caminho_xlsx) > os.path.getmtime(caminho)
        )
    )

    if precisa_atualizar:
        limpar_planilha_excel(caminho_xlsx, caminho)

    if not os.path.exists(caminho):
        print(f"Erro: O arquivo '{caminho}' não foi encontrado na pasta atual.")
        return

    series_numeros, df_dezenas = carregar_dados(caminho)

    if series_numeros is None or len(series_numeros) == 0:
        print("Não foi possível extrair dados do arquivo.")
        return

    stats = analise_estatistica(series_numeros)

    while True:
        print("\n" + "-" * 30)
        print(" MEGA SENA ANALYTICS ")
        print("-" * 30)
        print("1. Ver os Top 10 Números Mais Sorteados")
        print("2. Ver os 10 Menos Sorteados")
        print("3. Análise de Pares vs Ímpares")
        print("4. Pedir análise para o Gemini (IA)")
        print("5. Gráfico de Frequência (Barras)")
        print("6. Mapa de Calor (Heatmap)")
        print("7. Gráfico de Atrasos (última vez que saiu)")
        print("8. Ciclo das Dezenas (Métrica de Especialista)")
        print("9. Análise de Repetência (Déjà vu)")
        print("10. Filtros de Primos e Fibonacci")
        print("11. Analisar Meu Jogo")
        print("12. Análise de Agrupamento (K-Means)")
        print("13. Regras de Associação (Apriori)")
        print("14. Teste de Aleatoriedade (Qui-Quadrado)")
        print("15. Backtesting Histórico de Estratégias")
        print("16. Atualizar Listas de Jogos (API Caixa)")
        print("17. Sair")

        escolha = input("\nEscolha uma opção: ")

        if escolha == "1":
            print("\n--- TOP 10 MAIS SORTEADOS ---")
            df_top = stats["frequencia"].head(10).reset_index()
            df_top.columns = ["Número", "Frequência"]
            print(tabulate(df_top, headers="keys", tablefmt="fancy_grid", showindex=False))
        elif escolha == "2":
            print("\n--- TOP 10 MENOS SORTEADOS ---")
            df_bottom = stats["frequencia"].tail(10).reset_index()
            df_bottom.columns = ["Número", "Frequência"]
            print(tabulate(df_bottom, headers="keys", tablefmt="fancy_grid", showindex=False))
        elif escolha == "3":
            total = stats["pares"] + stats["impares"]
            perc_par = (stats["pares"] / total) * 100
            perc_impar = 100 - perc_par

            tabela_pares = [
                ["Pares", stats["pares"], f"{perc_par:.1f}%"],
                ["Ímpares", stats["impares"], f"{perc_impar:.1f}%"]
            ]
            print("\n--- ANÁLISE PAR vs ÍMPAR ---")
            print(tabulate(tabela_pares, headers=["Tipo", "Quantidade", "Porcentagem"], tablefmt="fancy_grid"))
        elif escolha == "4":
            consultar_gemini(stats, df_dezenas, series_numeros)
        elif escolha == "5":
            gerar_grafico_frequencia(series_numeros)
        elif escolha == "6":
            gerar_heatmap(df_dezenas)
        elif escolha == "7":
            gerar_grafico_atraso(df_dezenas)
        elif escolha == "8":
            ciclo, tamanho, faltam = analisar_ciclo(df_dezenas)
            print("\n--- CICLO DAS DEZENAS ---")
            print(f"Estamos no ciclo: {ciclo}")
            print(f"Tamanho atual do ciclo: {tamanho} sorteios")
            print(f"Faltam sair {len(faltam)} números: {faltam}")
            if len(faltam) <= 3:
                print("ALERTA: Ciclo próximo de fechar! Alta tendência para estes números.")
        elif escolha == "9":
            gerar_grafico_repetencia(df_dezenas)
        elif escolha == "10":
            gerar_grafico_primos_fibonacci(df_dezenas)
        elif escolha == "11":
            analisar_jogo_usuario(df_dezenas, stats)
        elif escolha == "12":
            analisar_clusters_kmeans(df_dezenas)
        elif escolha == "13":
            analisar_associacao_apriori(df_dezenas)
        elif escolha == "14":
            testar_aleatoriedade_qui_quadrado(series_numeros)
        elif escolha == "15":
            executar_backtesting(df_dezenas)
        elif escolha == "16":
            if atualizar_resultados_api(caminho):
                series_numeros, df_dezenas = carregar_dados(caminho)
                stats = analise_estatistica(series_numeros)
                print("📊 Memória do sistema recarregada com os novos concursos!")
        elif escolha == "17":
            print("Jogue conscientemente! Boa sorte!")
            break
        else:
            print("Opção inválida.")

if __name__ == "__main__":
    menu()