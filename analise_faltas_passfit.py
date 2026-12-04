#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análise de faltas (no-show) do PassFit
=====================================

O que o script faz, em ordem:
  1. Lê a base de reservas (.csv, .xlsx ou .ods) a partir do caminho informado.
  2. Limpa e prepara as variáveis (acentos, Sim/Nao, antecedência vazia, mês).
  3. Calcula a taxa de faltas geral e por segmento (o que a tabela dinâmica faria).
  4. Estima um modelo PROBIT da probabilidade de falta, com erros-padrão robustos.
  5. Calcula os EFEITOS MARGINAIS MÉDIOS (AME), com erros-padrão pelo método delta.
  6. Testa as 4 hipóteses (incluindo a interação lembrete × antecedência e testes
     de Wald conjuntos para horário e dia da semana).
  7. Roda robustez com LOGIT e MQO (modelo de probabilidade linear).
  8. Gera os 2 gráficos sugeridos e salva tudo numa pasta de resultados
     (PNG + planilha Excel com uma aba por tabela + resumo em texto).

Hipóteses testadas
  H1  Lembrete enviado REDUZ a probabilidade de falta.
  H2  Mais antecedência AUMENTA a probabilidade de falta.
  H2b O lembrete ATENUA o efeito da antecedência (interação).
  H3  Assinantes corporativos faltam MAIS que individuais.
  H4  Horário e dia da semana influenciam as faltas (Noite e sexta/fim de semana, mais).

Como usar
  Terminal:   python analise_faltas_passfit.py "C:/caminho/passfit.csv"
              python analise_faltas_passfit.py "passfit.xlsx" --aba 2026_12_04_passfit_reservas
              python analise_faltas_passfit.py          (o script pede o caminho)
  Spyder/Jupyter: preencha CAMINHO_PLANILHA abaixo e rode o arquivo.

Dependências: pandas, numpy, scipy, matplotlib (e openpyxl para salvar o Excel;
odfpy só se a base for .ods). Não precisa de statsmodels: o probit, o logit e
os efeitos marginais são estimados aqui mesmo, por máxima verossimilhança.
"""

import argparse
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")  # gera os gráficos em arquivo, sem precisar de janela
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO — ajuste aqui se quiser rodar sem passar argumentos
# ---------------------------------------------------------------------------
CAMINHO_PLANILHA = ""                       # ex.: r"C:\Users\Willian\passfit.csv"
ABA = "2026_12_04_passfit_reservas"         # usada só para .xlsx / .ods
PASTA_SAIDA = ""                            # vazio = pasta "resultados_passfit" ao lado da base
NIVEL_CONFIANCA = 0.90                      # nível do intervalo de confiança (ex.: 0.90, 0.95)
NIVEL_SIGNIFICANCIA = round(1 - NIVEL_CONFIANCA, 4)   # 0.10 — mantém IC e teste coerentes
Z_CRITICO = stats.norm.ppf(1 - NIVEL_SIGNIFICANCIA / 2)   # 1,645 para IC de 90%
ROTULO_IC = f"{100 * NIVEL_CONFIANCA:g}"                    # "90"

# Categorias de referência (o efeito de cada categoria é medido contra estas)
REFERENCIAS = {
    "faixa_horario": "Manha",
    "dia_semana": "Segunda",
    "modalidade": None,          # None = primeira em ordem alfabética
    "academia_parceira": None,
    "mes": None,
}
ORDEM_DIAS = ["Segunda", "Terca", "Quarta", "Quinta", "Sexta", "Sabado", "Domingo"]
ORDEM_HORARIOS = ["Manha", "Almoco", "Tarde", "Noite"]

COLUNAS_OBRIGATORIAS = [
    "id_reserva", "data_aula", "dia_semana", "faixa_horario", "modalidade",
    "academia_parceira", "tipo_assinatura", "antecedencia_dias",
]

# Cores: verde escuro = o que deve ser destacado; verde claro = o restante
COR_DESTAQUE = "#0b5d2a"   # verde escuro (contraste 8:1 sobre branco)
COR_SECUNDARIA = "#7cc493" # verde claro  (contraste 2:1 sobre branco)
COR_MEDIA = "#8a8a8a"      # cinza — linha da média geral
COR_TEXTO = "#191919"
COR_TEXTO_2 = "#666666"
COR_GRADE = "#e6e6e6"

# Rótulos com acento só para exibição nos gráficos
ROTULOS = {"Terca": "Terça", "Sabado": "Sábado", "Almoco": "Almoço", "Manha": "Manhã", "Danca": "Dança"}


def rotulo(txt):
    for k, v in ROTULOS.items():
        txt = re.sub(rf"\b{k}\b", v, txt)
    return txt


# ===========================================================================
# 1. LEITURA
# ===========================================================================
def pedir_caminho(args_caminho):
    caminho = args_caminho or CAMINHO_PLANILHA
    if not caminho:
        caminho = input("Informe o caminho da planilha (.csv, .xlsx ou .ods): ")
    caminho = caminho.strip().strip('"').strip("'")
    p = Path(caminho).expanduser()
    if not p.exists():
        sys.exit(f"\n[ERRO] Arquivo não encontrado: {p}")
    return p


def ler_base(caminho: Path, aba: str) -> pd.DataFrame:
    ext = caminho.suffix.lower()
    if ext in (".csv", ".txt"):
        print(f"Lendo CSV: {caminho.name}  (arquivos CSV não têm abas; a aba informada é ignorada)")
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(caminho, sep=None, engine="python", encoding=enc, dtype=str)
                break
            except UnicodeDecodeError:
                continue
        else:
            sys.exit("[ERRO] Não consegui ler o CSV (codificação desconhecida).")
    elif ext in (".xlsx", ".xlsm", ".xls", ".ods"):
        engine = "odf" if ext == ".ods" else None
        abas = pd.ExcelFile(caminho, engine=engine).sheet_names
        if aba not in abas:
            print(f"[AVISO] Aba '{aba}' não encontrada. Abas disponíveis: {abas}. Usando '{abas[0]}'.")
            aba = abas[0]
        print(f"Lendo {caminho.name}, aba '{aba}'")
        df = pd.read_excel(caminho, sheet_name=aba, engine=engine)
    else:
        sys.exit(f"[ERRO] Formato não suportado: {ext}. Use .csv, .xlsx ou .ods.")

    df.columns = [sem_acento(str(c)).strip().lower() for c in df.columns]
    faltando = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if faltando:
        sys.exit(f"[ERRO] Colunas ausentes na base: {faltando}\nColunas lidas: {list(df.columns)}")
    df = df.dropna(how="all")
    df = df[df["id_reserva"].notna() & (df["id_reserva"].astype(str).str.strip() != "")]
    return df.reset_index(drop=True)


# ===========================================================================
# 2. PREPARAÇÃO
# ===========================================================================
def sem_acento(txt):
    if pd.isna(txt):
        return txt
    txt = unicodedata.normalize("NFKD", str(txt))
    return "".join(c for c in txt if not unicodedata.combining(c)).strip()


def para_binario(serie: pd.Series) -> pd.Series:
    """Converte Sim/Nao, True/False, 1/0, '1,0' etc. em 1/0 (NaN se vazio)."""
    mapa = {"sim": 1, "s": 1, "yes": 1, "true": 1, "verdadeiro": 1, "1": 1,
            "nao": 0, "n": 0, "no": 0, "false": 0, "falso": 0, "0": 0}
    s = serie.map(lambda v: sem_acento(v).lower() if isinstance(v, str) else v)
    s = s.map(lambda v: re.sub(r"[.,]0+$", "", v) if isinstance(v, str) else v)
    s = s.map(lambda v: mapa.get(v, np.nan) if isinstance(v, str) else v)
    return pd.to_numeric(s, errors="coerce")


def extrair_mes(serie: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie.dt.strftime("%Y-%m")
    txt = serie.astype(str).str.strip()
    datas = pd.Series(pd.NaT, index=serie.index, dtype="datetime64[ns]")

    iso = txt.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")                     # 2026-03-15
    datas[iso] = pd.to_datetime(txt[iso].str[:10], format="%Y-%m-%d", errors="coerce")

    mm_aaaa = txt.str.match(r"^\d{1,2}[/-]\d{4}$")                      # 03/2026
    if mm_aaaa.any():
        p = txt[mm_aaaa].str.extract(r"^(\d{1,2})[/-](\d{4})$")
        datas[mm_aaaa] = pd.to_datetime(
            {"year": p[1].astype(int), "month": p[0].astype(int), "day": 1}, errors="coerce")

    resto = ~(iso | mm_aaaa)                                            # 15/03/2026
    datas[resto] = pd.to_datetime(txt[resto], dayfirst=True, errors="coerce", format="mixed")

    num = pd.to_numeric(txt, errors="coerce")                           # número serial do Excel/Calc
    serial = datas.isna() & num.between(20000, 80000)
    datas[serial] = pd.to_datetime("1899-12-30") + pd.to_timedelta(num[serial], unit="D")
    return datas.dt.strftime("%Y-%m")


def faixa_antecedencia(d):
    if pd.isna(d):
        return "Sem info"
    if d == 0:
        return "0 - mesmo dia"
    if d <= 2:
        return "1 a 2 dias"
    if d <= 6:
        return "3 a 6 dias"
    return "7 a 14 dias"


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["dia_semana", "faixa_horario", "modalidade", "academia_parceira", "tipo_assinatura"]:
        df[c] = df[c].map(sem_acento)
    df["dia_semana"] = df["dia_semana"].str.split("-").str[0].str.strip().str.capitalize()
    df["dia_semana"] = df["dia_semana"].replace({"Terca-feira": "Terca"})
    df["faixa_horario"] = df["faixa_horario"].str.capitalize()

    # Variável dependente: falta (1 = faltou)
    falta = para_binario(df["bool_faltou"]) if "bool_faltou" in df else pd.Series(np.nan, index=df.index)
    if "bool_compareceu" in df:
        via_comp = 1 - para_binario(df["bool_compareceu"])
    elif "compareceu" in df:
        via_comp = 1 - para_binario(df["compareceu"])
    else:
        via_comp = pd.Series(np.nan, index=df.index)
    if falta.notna().any() and via_comp.notna().any():
        diverg = ((falta - via_comp).abs() > 0) & falta.notna() & via_comp.notna()
        if diverg.any():
            print(f"[AVISO] {diverg.sum()} linhas com bool_faltou diferente de 1 - bool_compareceu. "
                  "Usando bool_faltou.")
    df["falta"] = falta.fillna(via_comp)

    # Lembrete (1 = enviado)
    if "bool_lembrete_enviado" in df:
        lemb = para_binario(df["bool_lembrete_enviado"])
        if "lembrete_enviado" in df:
            lemb = lemb.fillna(para_binario(df["lembrete_enviado"]))
    else:
        lemb = para_binario(df["lembrete_enviado"])
    df["lembrete"] = lemb

    df["corporativo"] = (df["tipo_assinatura"].str.lower().str.startswith("corp")).astype(int)

    ant = pd.to_numeric(df["antecedencia_dias"].astype(str).str.replace(",", ".")
                        .replace({"nan": None, "": None, "None": None}), errors="coerce")
    df["antec_faltante"] = ant.isna().astype(int)
    df["antecedencia"] = ant.fillna(0)
    if "faixa_antecedencia" in df and df["faixa_antecedencia"].notna().all():
        df["faixa_antecedencia"] = df["faixa_antecedencia"].map(sem_acento)
    else:
        df["faixa_antecedencia"] = ant.map(faixa_antecedencia)

    df["mes"] = extrair_mes(df["data_aula"])

    antes = len(df)
    df = df.dropna(subset=["falta", "lembrete", "dia_semana", "faixa_horario",
                           "modalidade", "academia_parceira", "tipo_assinatura"])
    if len(df) < antes:
        print(f"[AVISO] {antes - len(df)} linhas removidas por falta de informação essencial.")
    if df["mes"].isna().all():
        print("[AVISO] Não consegui ler as datas; o controle de mês ficará de fora.")
    elif df["mes"].isna().any():
        print(f"[AVISO] {df['mes'].isna().sum()} datas ilegíveis viraram a categoria 'Sem data'.")
        df["mes"] = df["mes"].fillna("Sem data")
    df["falta"] = df["falta"].astype(int)
    df["lembrete"] = df["lembrete"].astype(int)
    return df.reset_index(drop=True)


# ===========================================================================
# 3. DESCRITIVAS (o equivalente às tabelas dinâmicas)
# ===========================================================================
def ordenar_niveis(var, niveis):
    ordem = {"dia_semana": ORDEM_DIAS, "faixa_horario": ORDEM_HORARIOS}.get(var)
    if ordem:
        return sorted(niveis, key=lambda x: ordem.index(x) if x in ordem else 99)
    if var == "faixa_antecedencia":
        return sorted(niveis, key=chave_faixa)
    return sorted(niveis)


def chave_faixa(rotulo):
    m = re.match(r"^\s*(\d+)", str(rotulo))
    return int(m.group(1)) if m else 999


def descritivas(df):
    taxa_geral = df["falta"].mean()
    linhas = []
    variaveis = [("lembrete_enviado", "H1 Lembrete"), ("faixa_antecedencia", "H2 Antecedência"),
                 ("tipo_assinatura", "H3 Assinatura"), ("faixa_horario", "H4 Horário"),
                 ("dia_semana", "H4 Dia da semana"), ("modalidade", "Corte: modalidade"),
                 ("academia_parceira", "Corte: academia"), ("mes", "Corte: mês")]
    df = df.assign(lembrete_enviado=df["lembrete"].map({1: "Sim", 0: "Nao"}))
    for var, rotulo in variaveis:
        if var not in df or df[var].isna().all():
            continue
        g = df.groupby(var)["falta"].agg(reservas="count", faltas="sum", taxa_faltas="mean")
        g = g.loc[ordenar_niveis(var, g.index.tolist())]
        for nivel, r in g.iterrows():
            linhas.append({"bloco": rotulo, "variavel": var, "categoria": nivel,
                           "reservas": int(r.reservas), "faltas": int(r.faltas),
                           "taxa_faltas_%": 100 * r.taxa_faltas,
                           "dif_vs_media_pp": 100 * (r.taxa_faltas - taxa_geral)})
    tab = pd.DataFrame(linhas)

    cruz = (df.groupby(["faixa_antecedencia", "lembrete_enviado"])["falta"]
              .agg(["count", "mean"]).unstack("lembrete_enviado"))
    cruz = cruz.loc[ordenar_niveis("faixa_antecedencia", cruz.index.tolist())]
    cruz.columns = [f"{'reservas' if a == 'count' else 'taxa_faltas_%'} | lembrete={b}" for a, b in cruz.columns]
    for c in cruz.columns:
        if c.startswith("taxa"):
            cruz[c] = 100 * cruz[c]
    return taxa_geral, tab, cruz.reset_index()


# ===========================================================================
# 4. MATRIZ DO MODELO
# ===========================================================================
class Especificacao:
    """Guarda os níveis das categóricas para reconstruir X em cenários contrafactuais."""

    CATEGORICAS = ["faixa_horario", "dia_semana", "modalidade", "academia_parceira", "mes"]

    def __init__(self, df):
        self.niveis, self.refs = {}, {}
        for var in self.CATEGORICAS:
            if var not in df or df[var].isna().all() or df[var].nunique() < 2:
                continue
            niveis = ordenar_niveis(var, df[var].dropna().unique().tolist())
            ref = REFERENCIAS.get(var)
            if ref is None or ref not in niveis:
                ref = niveis[0]
            self.refs[var] = ref
            self.niveis[var] = [n for n in niveis if n != ref]
        self.usar_faltante = df["antec_faltante"].sum() > 0
        self.colunas = None

    def matriz(self, df):
        X = pd.DataFrame(index=df.index)
        X["const"] = 1.0
        X["lembrete"] = df["lembrete"].astype(float)
        X["antecedencia"] = df["antecedencia"].astype(float)
        X["lembrete_x_antecedencia"] = X["lembrete"] * X["antecedencia"]
        if self.usar_faltante:
            X["antec_faltante"] = df["antec_faltante"].astype(float)
        X["corporativo"] = df["corporativo"].astype(float)
        for var, niveis in self.niveis.items():
            for n in niveis:
                X[f"{var}[{n}]"] = (df[var] == n).astype(float)
        if self.colunas is not None:
            X = X[self.colunas]
        return X

    def ajustar_colunas(self, X):
        """Remove colunas sem variação ou colineares (para o modelo ser estimável)."""
        manter = [c for c in X.columns if c == "const" or X[c].std() > 0]
        removidas = [c for c in X.columns if c not in manter]
        escolhidas = []
        for c in manter:
            teste = X[escolhidas + [c]].to_numpy()
            if np.linalg.matrix_rank(teste) == len(escolhidas) + 1:
                escolhidas.append(c)
            else:
                removidas.append(c)
        if removidas:
            print(f"[AVISO] Variáveis removidas por falta de variação/colinearidade: {removidas}")
        self.colunas = escolhidas
        return X[escolhidas]


# ===========================================================================
# 5. ESTIMAÇÃO (probit, logit e MQO)
# ===========================================================================
def _logcdf_pdf(z, link):
    if link == "probit":
        return stats.norm.logcdf(z), stats.norm.logpdf(z)
    # logit
    logcdf = -np.logaddexp(0, -z)
    logpdf = -z - 2 * np.logaddexp(0, -z)
    return logcdf, logpdf


def cdf(z, link):
    return stats.norm.cdf(z) if link == "probit" else 1 / (1 + np.exp(-z))


def pdf(z, link):
    return stats.norm.pdf(z) if link == "probit" else np.exp(-z) / (1 + np.exp(-z)) ** 2


def estimar_binario(y, X, link="probit", max_iter=200, tol=1e-10):
    """Máxima verossimilhança por Newton-Raphson. Retorna dicionário com b, V robusta etc."""
    Xn, y = X.to_numpy(float), np.asarray(y, float)
    n, k = Xn.shape
    q = 2 * y - 1
    b = np.zeros(k)

    def loglik(beta):
        return stats.norm.logcdf(q * (Xn @ beta)).sum() if link == "probit" else \
            (-np.logaddexp(0, -(q * (Xn @ beta)))).sum()

    ll = loglik(b)
    convergiu = False
    for _ in range(max_iter):
        z = q * (Xn @ b)
        logc, logp = _logcdf_pdf(z, link)
        if link == "probit":
            lam = q * np.exp(logp - logc)                   # inverse Mills ratio
            w = lam * (lam + Xn @ b)
        else:
            p = cdf(Xn @ b, "logit")
            lam = y - p
            w = p * (1 - p)
        grad = Xn.T @ lam
        H = -(Xn * w[:, None]).T @ Xn
        passo = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            b_novo = b - t * passo
            ll_novo = loglik(b_novo)
            if ll_novo >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        if abs(ll_novo - ll) < tol and np.max(np.abs(b_novo - b)) < 1e-7:
            b, ll = b_novo, ll_novo
            convergiu = True
            break
        b, ll = b_novo, ll_novo

    # Escores individuais e Hessiana no ótimo
    xb = Xn @ b
    if link == "probit":
        logc, logp = _logcdf_pdf(q * xb, link)
        lam = q * np.exp(logp - logc)
        w = lam * (lam + xb)
    else:
        p = cdf(xb, "logit")
        lam, w = y - p, p * (1 - p)
    H = -(Xn * w[:, None]).T @ Xn
    Hinv = np.linalg.inv(H)
    S = Xn * lam[:, None]
    V_rob = Hinv @ (S.T @ S) @ Hinv * n / (n - 1)          # sanduíche (como o "robust" do Stata)

    p_bar = y.mean()
    ll0 = n * (p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar))
    if not convergiu:
        print(f"[AVISO] O {link} não convergiu totalmente; interprete com cautela.")
    if np.any(np.abs(b) > 7):
        print(f"[AVISO] Coeficientes muito grandes no {link}: pode haver separação perfeita "
              "(alguma categoria em que todos faltam ou ninguém falta).")
    return {"link": link, "b": b, "V": V_rob, "colunas": list(X.columns), "ll": ll, "ll0": ll0,
            "n": n, "k": k, "convergiu": convergiu, "xb": xb}


def estimar_mqo(y, X):
    Xn, y = X.to_numpy(float), np.asarray(y, float)
    n, k = Xn.shape
    XtX_inv = np.linalg.inv(Xn.T @ Xn)
    b = XtX_inv @ Xn.T @ y
    e = y - Xn @ b
    V = XtX_inv @ (Xn.T * e ** 2) @ Xn @ XtX_inv * n / (n - k)   # HC1
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"link": "mqo", "b": b, "V": V, "colunas": list(X.columns), "n": n, "k": k, "r2": r2}


def tabela_coeficientes(m):
    se = np.sqrt(np.diag(m["V"]))
    z = m["b"] / se
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame({"variavel": m["colunas"], "coeficiente": m["b"], "erro_padrao_robusto": se,
                         "z": z, "p_valor": p,
                         f"IC{ROTULO_IC}_inf": m["b"] - Z_CRITICO * se,
                         f"IC{ROTULO_IC}_sup": m["b"] + Z_CRITICO * se})


def teste_wald(m, prefixo):
    idx = [i for i, c in enumerate(m["colunas"]) if c.startswith(prefixo + "[")]
    if not idx:
        return None
    R = np.zeros((len(idx), len(m["b"])))
    for j, i in enumerate(idx):
        R[j, i] = 1
    Rb = R @ m["b"]
    W = float(Rb @ np.linalg.inv(R @ m["V"] @ R.T) @ Rb)
    return {"teste": f"Todas as dummies de {prefixo} = 0", "estatistica_chi2": W,
            "graus_liberdade": len(idx), "p_valor": stats.chi2.sf(W, len(idx))}


def auc(y, p):
    y = np.asarray(y)
    r = stats.rankdata(p)
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ===========================================================================
# 6. EFEITOS MARGINAIS MÉDIOS (AME) com método delta
# ===========================================================================
def prever(m, X, b=None):
    b = m["b"] if b is None else b
    xb = X.to_numpy(float) @ b
    return xb if m["link"] == "mqo" else cdf(xb, m["link"])


def ame_contrafactual(m, X1, X0):
    """AME = média[P(X1) - P(X0)], com erro-padrão pelo método delta (gradiente analítico)."""
    A1, A0 = X1.to_numpy(float), X0.to_numpy(float)
    b = m["b"]
    if m["link"] == "mqo":
        efeito = (A1 @ b - A0 @ b).mean()
        grad = (A1 - A0).mean(axis=0)
    else:
        z1, z0 = A1 @ b, A0 @ b
        efeito = (cdf(z1, m["link"]) - cdf(z0, m["link"])).mean()
        grad = (pdf(z1, m["link"])[:, None] * A1 - pdf(z0, m["link"])[:, None] * A0).mean(axis=0)
    se = float(np.sqrt(grad @ m["V"] @ grad))
    return efeito, se, grad


def ame_derivada(m, X, var, pesos_extra=None):
    """Derivada média dP/dx para uma variável contínua (considera a interação com lembrete)."""
    A = X.to_numpy(float)
    b = m["b"]
    cols = m["colunas"]
    i_var = cols.index(var)
    i_int = cols.index("lembrete_x_antecedencia") if "lembrete_x_antecedencia" in cols else None
    lemb = X["lembrete"].to_numpy(float)
    dz = b[i_var] + (b[i_int] * lemb if i_int is not None else 0)       # d(xb)/dx por observação
    if m["link"] == "mqo":
        efeito = dz.mean()
        grad = np.zeros_like(b)
        grad[i_var] = 1
        if i_int is not None:
            grad[i_int] = lemb.mean()
    else:
        z = A @ b
        f = pdf(z, m["link"])
        if m["link"] == "probit":
            fprime = -z * f
        else:
            p = cdf(z, "logit")
            fprime = f * (1 - 2 * p)
        efeito = (f * dz).mean()
        grad = (fprime * dz)[:, None] * A
        grad = grad.mean(axis=0)
        grad[i_var] += f.mean()
        if i_int is not None:
            grad[i_int] += (f * lemb).mean()
    se = float(np.sqrt(grad @ m["V"] @ grad))
    return efeito, se, grad


def linha_ame(fator, hipotese, efeito, se, descricao):
    z = efeito / se if se > 0 else np.nan
    p = 2 * stats.norm.sf(abs(z)) if se > 0 else np.nan
    return {"hipotese": hipotese, "fator": fator, "descricao": descricao,
            "AME_pp": 100 * efeito, "erro_padrao_pp": 100 * se,
            "IC_inf_pp": 100 * (efeito - Z_CRITICO * se), "IC_sup_pp": 100 * (efeito + Z_CRITICO * se),
            "p_valor": p}


def efeitos_marginais(m, df, esp):
    linhas = []
    X = esp.matriz(df)

    def cenario(**mudancas):
        d = df.copy()
        for k, v in mudancas.items():
            d[k] = v
        return esp.matriz(d)

    # H1 — lembrete (diferença discreta: todos com lembrete vs todos sem)
    e, s, _ = ame_contrafactual(m, cenario(lembrete=1), cenario(lembrete=0))
    linhas.append(linha_ame("Lembrete enviado", "H1", e, s, "Com lembrete vs sem lembrete"))

    # H2 — antecedência (só reservas com antecedência registrada)
    reg = df["antec_faltante"] == 0
    d_reg = df[reg]
    X_reg = esp.matriz(d_reg)
    e, s, _ = ame_derivada(m, X_reg, "antecedencia")
    linhas.append(linha_ame("+1 dia de antecedência", "H2", e, s, "Derivada média, por dia"))
    X7 = esp.matriz(d_reg.assign(antecedencia=7))
    X0 = esp.matriz(d_reg.assign(antecedencia=0))
    e, s, _ = ame_contrafactual(m, X7, X0)
    linhas.append(linha_ame("Reservar 7 dias antes (vs no dia)", "H2", e, s,
                            "Antecedência de 7 dias vs mesmo dia"))

    # H2b — efeito da antecedência COM vs SEM lembrete (mesma população, contrafactual)
    efeitos_grupo = {}
    for g in (0, 1):
        Xg = esp.matriz(d_reg.assign(lembrete=g))
        e, s, grad = ame_derivada(m, Xg, "antecedencia")
        efeitos_grupo[g] = (e, grad)
        rot = "com" if g else "sem"
        linhas.append(linha_ame(f"+1 dia de antecedência ({rot} lembrete)", "H2b", e, s,
                                f"Efeito por dia se todos estivessem {rot} lembrete"))
    dif = efeitos_grupo[1][0] - efeitos_grupo[0][0]
    g_dif = efeitos_grupo[1][1] - efeitos_grupo[0][1]
    s_dif = float(np.sqrt(g_dif @ m["V"] @ g_dif))
    linhas.append(linha_ame("Diferença (com − sem lembrete)", "H2b", dif, s_dif,
                            "Negativo = lembrete atenua o efeito da antecedência"))

    # H3 — corporativo
    e, s, _ = ame_contrafactual(m, cenario(corporativo=1), cenario(corporativo=0))
    linhas.append(linha_ame("Assinatura corporativa", "H3", e, s, "Corporativo vs individual"))

    # H4 — horário e dia (cada categoria vs a referência)
    for var, hip in (("faixa_horario", "H4"), ("dia_semana", "H4")):
        if var not in esp.niveis:
            continue
        ref = esp.refs[var]
        X_ref = cenario(**{var: ref})
        for n in esp.niveis[var]:
            if f"{var}[{n}]" not in esp.colunas:
                continue
            e, s, _ = ame_contrafactual(m, cenario(**{var: n}), X_ref)
            nome = f"{'Horário' if var == 'faixa_horario' else 'Dia'}: {n}"
            linhas.append(linha_ame(nome, hip, e, s, f"{n} vs {ref}"))

    # Diagnóstico — antecedência não registrada
    if esp.usar_faltante and "antec_faltante" in esp.colunas:
        X1 = cenario(antec_faltante=1, antecedencia=0)
        X0 = cenario(antec_faltante=0, antecedencia=0)
        e, s, _ = ame_contrafactual(m, X1, X0)
        linhas.append(linha_ame("Antecedência não registrada", "Diagnóstico", e, s,
                                "Sem registro vs reserva no mesmo dia"))
    return pd.DataFrame(linhas)


# ===========================================================================
# 7. VEREDITO DAS HIPÓTESES
# ===========================================================================
def veredito(ame, sinal_esperado, alpha=NIVEL_SIGNIFICANCIA):
    if pd.isna(ame.p_valor) or ame.p_valor >= alpha:
        return "Não confirmada (efeito não significativo)"
    if np.sign(ame.AME_pp) == sinal_esperado:
        return "Confirmada"
    return "Rejeitada (efeito significativo no sentido contrário)"


def resumo_hipoteses(tab_ame, wald, alpha=NIVEL_SIGNIFICANCIA):
    def pega(fator):
        r = tab_ame[tab_ame["fator"] == fator]
        return r.iloc[0] if len(r) else None

    linhas = []
    for hip, fator, sinal, texto in [
        ("H1", "Lembrete enviado", -1, "Lembrete reduz a falta"),
        ("H2", "+1 dia de antecedência", +1, "Mais antecedência aumenta a falta"),
        ("H2b", "Diferença (com − sem lembrete)", -1, "Lembrete atenua o efeito da antecedência"),
        ("H3", "Assinatura corporativa", +1, "Corporativos faltam mais"),
    ]:
        r = pega(fator)
        if r is None:
            continue
        linhas.append({"hipotese": hip, "enunciado": texto,
                       "evidencia": f"AME = {r.AME_pp:+.2f} p.p. (p = {r.p_valor:.3f})",
                       "resultado": veredito(r, sinal, alpha)})

    partes, conf = [], []
    for w in wald:
        if w is None:
            continue
        partes.append(f"{w['teste'].split(' de ')[-1].split(' =')[0]}: chi2 = "
                      f"{w['estatistica_chi2']:.1f}, p = {w['p_valor']:.3f}")
        conf.append(w["p_valor"] < alpha)
    noite = pega("Horário: Noite")
    if noite is not None:
        partes.append(f"Noite vs Manhã: {noite.AME_pp:+.2f} p.p. (p = {noite.p_valor:.3f})")
    if conf:
        res = ("Confirmada (horário e/ou dia importam em conjunto)" if any(conf)
               else "Não confirmada (horário e dia não são significativos em conjunto)")
        linhas.append({"hipotese": "H4", "enunciado": "Horário e dia da semana influenciam a falta",
                       "evidencia": " | ".join(partes), "resultado": res})
    return pd.DataFrame(linhas)


# ===========================================================================
# 8. GRÁFICOS
# ===========================================================================
def _estilo_eixos(ax):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(COR_GRADE)
    ax.tick_params(colors=COR_TEXTO_2, length=0)
    ax.grid(axis="x", color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def grafico_efeitos(tab_ame, taxa_geral, arquivo, alpha=NIVEL_SIGNIFICANCIA):
    import textwrap
    from matplotlib.lines import Line2D

    usar = tab_ame[tab_ame["hipotese"].isin(["H1", "H3", "H4"]) |
                   (tab_ame["fator"] == "Reservar 7 dias antes (vs no dia)")].copy()
    usar = usar.sort_values("AME_pp").reset_index(drop=True)
    sig = (usar["p_valor"] < alpha).to_numpy()
    cores = np.where(sig, COR_DESTAQUE, COR_SECUNDARIA)

    altura = 0.5 * len(usar) + 2.6
    fig, ax = plt.subplots(figsize=(9, altura), dpi=200)
    ax.axvline(0, color=COR_TEXTO_2, linewidth=1)
    for i, r in usar.iterrows():
        ax.plot([r.IC_inf_pp, r.IC_sup_pp], [i, i], color=cores[i], linewidth=2.2,
                solid_capstyle="round")
        ax.plot(r.AME_pp, i, "o", markersize=8, color=cores[i], markeredgecolor="white",
                markeredgewidth=1.5, zorder=3)
        lado = r.IC_sup_pp if r.AME_pp >= 0 else r.IC_inf_pp
        ax.annotate(f"{r.AME_pp:+.1f} p.p.", (lado, i),
                    xytext=(6 if r.AME_pp >= 0 else -6, 0), textcoords="offset points",
                    ha="left" if r.AME_pp >= 0 else "right", va="center", fontsize=8.5,
                    color=COR_TEXTO, fontweight="bold" if sig[i] else "normal")
    ax.set_yticks(np.arange(len(usar)), [rotulo(f) for f in usar["fator"]], fontsize=9.5)
    for tick, destaque in zip(ax.get_yticklabels(), sig):
        tick.set_color(COR_TEXTO if destaque else COR_TEXTO_2)
        tick.set_fontweight("bold" if destaque else "normal")
    ax.set_xlabel("Efeito sobre a probabilidade de falta (pontos percentuais)",
                  fontsize=9.5, color=COR_TEXTO_2)
    _estilo_eixos(ax)
    lim = max(abs(usar["IC_inf_pp"]).max(), abs(usar["IC_sup_pp"]).max()) * 1.35
    ax.set_xlim(-lim, lim)

    sigs = usar[sig]
    if len(sigs):
        top = sigs.loc[sigs["AME_pp"].abs().idxmax()]
        verbo = "aumenta" if top.AME_pp > 0 else "reduz"
        titulo = f"{rotulo(top.fator)} {verbo} a chance de falta em {abs(top.AME_pp):.0f} p.p."
    else:
        titulo = "Nenhum fator altera a chance de falta de forma significativa"
    fig.suptitle(titulo, x=0.02, y=1 - 0.2 / altura, ha="left", va="top", fontsize=13,
                 fontweight="bold", color=COR_TEXTO)
    fig.text(0.02, 1 - 0.55 / altura, f"Efeitos marginais médios do probit, com IC de {ROTULO_IC}%. "
             f"Taxa média de faltas: {100 * taxa_geral:.1f}%", ha="left", va="top", fontsize=9.5,
             color=COR_TEXTO_2)

    leg = [Line2D([], [], marker="o", linestyle="-", color=COR_DESTAQUE, markersize=7,
                  label=f"Significativo (p < {alpha:.2f})".replace(".", ",")),
           Line2D([], [], marker="o", linestyle="-", color=COR_SECUNDARIA, markersize=7,
                  label=f"Não significativo (p ≥ {alpha:.2f})".replace(".", ","))]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.015, 1 - 0.82 / altura),
               frameon=False, fontsize=8.5, labelcolor=COR_TEXTO_2, ncol=2)
    nota = ("Cada efeito considera os demais fatores constantes (inclui controles de modalidade, "
            "academia e mês). Categorias comparadas com Manhã, Segunda, Individual e Sem lembrete. "
            "Efeito à direita do zero aumenta a falta; à esquerda, reduz.")
    fig.text(0.02, 0.01, "\n".join(textwrap.wrap(nota, 135)), fontsize=7.5, color=COR_TEXTO_2,
             va="bottom")
    # Margem esquerda calculada pelo tamanho real do maior rótulo (evita cortar o texto)
    fig.canvas.draw()
    larg_rotulo = max(t.get_window_extent().width for t in ax.get_yticklabels())
    esquerda = min(0.45, (larg_rotulo + 24) / (fig.get_figwidth() * fig.dpi) + 0.02)
    fig.subplots_adjust(left=max(0.2, esquerda), right=0.97, top=1 - 1.3 / altura,
                        bottom=1.0 / altura)
    fig.savefig(arquivo, facecolor="white")
    plt.close(fig)


def _posicionar_rotulos(alto, baixo, h):
    """Decide onde cada rótulo vai, em unidades de dados, para não sobrepor nada.
    Retorna (pos_alto, pos_baixo) com valores 'acima', 'abaixo' ou 'direita'."""
    pos_alto = "acima"
    if baixo - 1.25 * h > 0:                 # cabe embaixo do ponto sem encostar no eixo
        pos_baixo = "abaixo"
    elif alto - baixo > 2.3 * h:             # cabe entre os dois pontos
        pos_baixo = "acima"
    else:                                    # pontos colados e perto do zero: vai para o lado
        pos_baixo = "direita"
    return pos_alto, pos_baixo


def grafico_antecedencia(df, taxa_geral, arquivo):
    from matplotlib.lines import Line2D

    d = df[df["faixa_antecedencia"] != "Sem info"]
    tab = d.groupby(["faixa_antecedencia", "lembrete"])["falta"].agg(["mean", "count"]).reset_index()
    faixas = ordenar_niveis("faixa_antecedencia", tab["faixa_antecedencia"].unique().tolist())
    x = np.arange(len(faixas))

    series = {}
    for g in (0, 1):
        s_ = tab[tab["lembrete"] == g].set_index("faixa_antecedencia").reindex(faixas)
        series[g] = (100 * s_["mean"].to_numpy(), s_["count"].fillna(0).astype(int).to_numpy())

    ymax = max(np.nanmax(series[0][0]), np.nanmax(series[1][0]), 100 * taxa_geral)
    topo = ymax * 1.22
    h = topo * 0.065                          # altura aproximada de um rótulo, em % do eixo

    altura = 5.6
    fig, ax = plt.subplots(figsize=(9, altura), dpi=200)
    ax.set_ylim(0, topo)
    ax.axhline(100 * taxa_geral, color=COR_MEDIA, linestyle=(0, (4, 3)), linewidth=1, zorder=1)

    estilo = {0: (COR_DESTAQUE, "Sem lembrete", 2.6), 1: (COR_SECUNDARIA, "Com lembrete", 2.0)}
    for g, (cor, nome, lw) in estilo.items():
        ax.plot(x, series[g][0], color=cor, linewidth=lw, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3 if g == 0 else 2)

    caixa = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9)
    for i in range(len(faixas)):
        v0, v1 = series[0][0][i], series[1][0][i]
        valores = {g: v for g, v in ((0, v0), (1, v1)) if not np.isnan(v)}
        if not valores:
            continue
        if len(valores) == 2:
            g_alto = 0 if v0 >= v1 else 1
            pos = dict(zip((g_alto, 1 - g_alto), _posicionar_rotulos(valores[g_alto], valores[1 - g_alto], h)))
        else:
            pos = {g: "acima" for g in valores}
        for g, v in valores.items():
            desloc = {"acima": ((0, 11), "center", "bottom"),
                      "abaixo": ((0, -11), "center", "top"),
                      "direita": ((-11, 0), "right", "center") if i == 0 else
                                 ((11, 0), "left", "center")}[pos[g]]
            ax.annotate(f"{v:.0f}%", (x[i], v), xytext=desloc[0], textcoords="offset points",
                        ha=desloc[1], va=desloc[2], fontsize=9.5, bbox=caixa, zorder=4,
                        color=COR_TEXTO if g == 0 else COR_TEXTO_2,
                        fontweight="bold" if g == 0 else "normal")

    # Nome de cada série no fim da linha, afastando os dois se ficarem próximos
    fim = {g: series[g][0][-1] for g in (0, 1)}
    if not any(np.isnan(v) for v in fim.values()) and abs(fim[0] - fim[1]) < 1.2 * h:
        meio = (fim[0] + fim[1]) / 2
        sinal = 1 if fim[0] >= fim[1] else -1
        fim = {0: meio + sinal * 0.6 * h, 1: meio - sinal * 0.6 * h}
    for g, (cor, nome, _) in estilo.items():
        if not np.isnan(fim[g]):
            ax.annotate(nome, (x[-1], series[g][0][-1]), xytext=(x[-1] + 0.33, fim[g]),
                        textcoords="data", va="center", ha="left", fontsize=9.5, color=cor,
                        fontweight="bold")

    rot_x = [f"{rotulo(f)}\n{n0} | {n1}" for f, n0, n1 in zip(faixas, series[0][1], series[1][1])]
    ax.set_xticks(x, rot_x, fontsize=9.5, color=COR_TEXTO)
    ax.set_xlim(-0.55, len(faixas) - 1 + 1.05)
    ax.set_ylabel("Taxa de faltas (%)", fontsize=9.5, color=COR_TEXTO_2)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(COR_GRADE)
    ax.tick_params(colors=COR_TEXTO_2, length=0)
    ax.tick_params(axis="x", pad=6)
    ax.grid(axis="y", color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)

    leg = [Line2D([], [], color=COR_DESTAQUE, linewidth=2.6, marker="o", markersize=7,
                  label="Sem lembrete"),
           Line2D([], [], color=COR_SECUNDARIA, linewidth=2, marker="o", markersize=7,
                  label="Com lembrete"),
           Line2D([], [], color=COR_MEDIA, linewidth=1, linestyle=(0, (4, 3)),
                  label=f"Média geral ({100 * taxa_geral:.1f}%)".replace(".", ","))]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.015, 1 - 0.82 / altura),
               frameon=False, fontsize=8.5, labelcolor=COR_TEXTO_2, ncol=3)

    sem = pd.Series(series[0][0])
    com = pd.Series(series[1][0])
    sobe_sem = sem.iloc[-1] - sem.iloc[0]
    sobe_com = com.iloc[-1] - com.iloc[0]
    if sobe_sem > 5 and sobe_sem > sobe_com + 5:
        titulo = "Sem lembrete, quem reserva com antecedência falta muito mais"
    elif sobe_sem > 5 and sobe_com > 5:
        titulo = "Quanto maior a antecedência, maior a falta, com ou sem lembrete"
    elif (sem - com).mean() > 5:
        titulo = "Reservas sem lembrete faltam mais em todas as faixas de antecedência"
    else:
        titulo = "Taxa de faltas por antecedência da reserva, com e sem lembrete"
    fig.suptitle(titulo, x=0.02, y=1 - 0.2 / altura, ha="left", va="top", fontsize=13,
                 fontweight="bold", color=COR_TEXTO)
    fig.text(0.02, 1 - 0.55 / altura, "Taxa de faltas observada, por antecedência da reserva",
             ha="left", va="top", fontsize=9.5, color=COR_TEXTO_2)

    nota = "Abaixo de cada faixa: nº de reservas sem lembrete | com lembrete."
    sem_info = df[df["faixa_antecedencia"] == "Sem info"]
    if len(sem_info):
        nota += (f" Fora do gráfico: {len(sem_info)} reservas sem antecedência registrada "
                 f"(taxa de faltas de {100 * sem_info['falta'].mean():.1f}%).")
    fig.text(0.02, 0.01, nota, fontsize=7.5, color=COR_TEXTO_2, va="bottom")
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - 1.3 / altura, bottom=0.95 / altura)
    fig.savefig(arquivo, facecolor="white")
    plt.close(fig)


# ===========================================================================
# 9. EXECUÇÃO
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Análise de faltas do PassFit (probit)")
    parser.add_argument("caminho", nargs="?", default="", help="Caminho da base (.csv, .xlsx, .ods)")
    parser.add_argument("--aba", default=ABA, help="Nome da aba (para .xlsx/.ods)")
    parser.add_argument("--saida", default=PASTA_SAIDA, help="Pasta onde salvar os resultados")
    args, _ = parser.parse_known_args()          # parse_known_args: funciona também no Jupyter

    caminho = pedir_caminho(args.caminho)
    pasta = Path(args.saida) if args.saida else caminho.parent / "resultados_passfit"
    pasta.mkdir(parents=True, exist_ok=True)

    bruto = ler_base(caminho, args.aba)
    df = preparar(bruto)
    print(f"\nBase pronta: {len(df)} reservas | meses: {sorted(df['mes'].dropna().unique())}")

    # --- Descritivas ---
    taxa_geral, tab_desc, cruz = descritivas(df)
    print(f"Taxa de faltas geral: {100 * taxa_geral:.1f}%  ({int(df['falta'].sum())} faltas)")

    # --- Modelos ---
    esp = Especificacao(df)
    X = esp.ajustar_colunas(esp.matriz(df))
    y = df["falta"].to_numpy()
    if len(df) < 10 * X.shape[1]:
        print(f"[AVISO] Poucas observações por parâmetro ({len(df)} obs, {X.shape[1]} parâmetros).")

    probit = estimar_binario(y, X, "probit")
    logit = estimar_binario(y, X, "logit")
    mqo = estimar_mqo(y, X)

    coef_probit = tabela_coeficientes(probit)
    ame_probit = efeitos_marginais(probit, df, esp)
    ame_logit = efeitos_marginais(logit, df, esp)
    ame_mqo = efeitos_marginais(mqo, df, esp)

    wald = [teste_wald(probit, "faixa_horario"), teste_wald(probit, "dia_semana"),
            teste_wald(probit, "modalidade"), teste_wald(probit, "academia_parceira"),
            teste_wald(probit, "mes")]
    tab_wald = pd.DataFrame([w for w in wald if w is not None])

    p_hat = prever(probit, X)
    ajuste = pd.DataFrame([
        {"medida": "Observações", "valor": probit["n"]},
        {"medida": "Parâmetros", "valor": probit["k"]},
        {"medida": "Log-verossimilhança", "valor": probit["ll"]},
        {"medida": "Log-verossimilhança (só constante)", "valor": probit["ll0"]},
        {"medida": "Pseudo-R² de McFadden", "valor": 1 - probit["ll"] / probit["ll0"]},
        {"medida": "Teste LR (chi2) de significância global",
         "valor": 2 * (probit["ll"] - probit["ll0"])},
        {"medida": "p-valor do teste LR", "valor": stats.chi2.sf(2 * (probit["ll"] - probit["ll0"]),
                                                                  probit["k"] - 1)},
        {"medida": "AUC (capacidade de separar quem falta)", "valor": auc(y, p_hat)},
        {"medida": "% de acertos (corte 50%)", "valor": 100 * ((p_hat >= 0.5) == y).mean()},
        {"medida": f"% de acertos (corte = taxa média {100 * taxa_geral:.1f}%)",
         "valor": 100 * ((p_hat >= taxa_geral) == y).mean()},
        {"medida": "Convergiu", "valor": probit["convergiu"]},
    ])

    robustez = ame_probit[["hipotese", "fator", "AME_pp", "p_valor"]].rename(
        columns={"AME_pp": "probit_AME_pp", "p_valor": "probit_p"})
    robustez["logit_AME_pp"] = ame_logit["AME_pp"].values
    robustez["logit_p"] = ame_logit["p_valor"].values
    robustez["MQO_AME_pp"] = ame_mqo["AME_pp"].values
    robustez["MQO_p"] = ame_mqo["p_valor"].values
    mesmo_sinal = (np.sign(robustez["probit_AME_pp"]) == np.sign(robustez["logit_AME_pp"])) & \
                  (np.sign(robustez["probit_AME_pp"]) == np.sign(robustez["MQO_AME_pp"]))
    robustez["mesmo_sinal_nos_3"] = np.where(mesmo_sinal, "Sim", "Nao")

    hipoteses = resumo_hipoteses(ame_probit, [teste_wald(probit, "faixa_horario"),
                                              teste_wald(probit, "dia_semana")])

    # --- Gráficos ---
    g1 = pasta / "grafico1_efeitos_marginais.png"
    g2 = pasta / "grafico2_antecedencia_x_lembrete.png"
    grafico_efeitos(ame_probit, taxa_geral, g1)
    grafico_antecedencia(df, taxa_geral, g2)

    # --- Salvar ---
    excel = pasta / "resultados_passfit.xlsx"
    try:
        with pd.ExcelWriter(excel) as w:
            hipoteses.to_excel(w, sheet_name="Resumo hipoteses", index=False)
            tab_desc.round(2).to_excel(w, sheet_name="Taxas por segmento", index=False)
            cruz.round(2).to_excel(w, sheet_name="Antecedencia x lembrete", index=False)
            ame_probit.round(4).to_excel(w, sheet_name="Efeitos marginais (AME)", index=False)
            coef_probit.round(4).to_excel(w, sheet_name="Coeficientes probit", index=False)
            tab_wald.round(4).to_excel(w, sheet_name="Testes de Wald", index=False)
            ajuste.to_excel(w, sheet_name="Ajuste do modelo", index=False)
            robustez.round(4).to_excel(w, sheet_name="Robustez", index=False)
    except (ImportError, ModuleNotFoundError):
        excel = pasta / "resultados_passfit_csv"
        excel.mkdir(exist_ok=True)
        for nome, t in [("resumo_hipoteses", hipoteses), ("taxas_por_segmento", tab_desc),
                        ("antecedencia_x_lembrete", cruz), ("efeitos_marginais", ame_probit),
                        ("coeficientes_probit", coef_probit), ("testes_wald", tab_wald),
                        ("ajuste", ajuste), ("robustez", robustez)]:
            t.to_csv(excel / f"{nome}.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
        print("[AVISO] openpyxl não instalado: tabelas salvas em CSV.")

    pd.set_option("display.width", 160, "display.max_columns", 20, "display.max_colwidth", 70)
    texto = []
    texto.append("=" * 78)
    texto.append("ANÁLISE DE FALTAS — PASSFIT")
    texto.append("=" * 78)
    texto.append(f"Base: {caminho.name} | {len(df)} reservas | período: "
                 f"{df['mes'].min()} a {df['mes'].max()}")
    texto.append(f"Taxa de faltas geral: {100 * taxa_geral:.1f}%\n")
    texto.append("RESUMO DAS HIPÓTESES (probit, efeitos marginais médios, erros robustos)")
    texto.append(hipoteses.to_string(index=False))
    texto.append("\nEFEITOS MARGINAIS MÉDIOS (p.p. na probabilidade de falta)")
    texto.append(ame_probit[["hipotese", "fator", "AME_pp", "erro_padrao_pp", "p_valor"]]
                 .round(3).to_string(index=False))
    texto.append("\nTESTES DE WALD CONJUNTOS")
    texto.append(tab_wald.round(4).to_string(index=False))
    texto.append("\nAJUSTE DO MODELO")
    texto.append(ajuste.to_string(index=False))
    texto.append("\nROBUSTEZ (probit x logit x MQO)")
    texto.append(robustez.round(3).to_string(index=False))
    texto.append("\nObservação: dados observacionais. Os efeitos indicam associação controlada, "
                 "não causalidade.\nSe o lembrete não é enviado ao acaso, confirme o efeito com um teste A/B.")
    texto = "\n".join(texto)
    print("\n" + texto)
    (pasta / "resumo_analise.txt").write_text(texto, encoding="utf-8")

    print(f"\nArquivos salvos em: {pasta}")
    print(f"  - {g1.name}\n  - {g2.name}\n  - {excel.name}\n  - resumo_analise.txt")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        main()
