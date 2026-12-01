"""Métrica do artigo (MAE), resumo estatístico e testes.

MAE de uma repetição: média, sobre as trajetórias, do MAE de cada trajetória contra a série
observada (Equações do MAE na Seção de Metodologia do artigo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def metricas(P: np.ndarray, y: np.ndarray) -> dict:
    """P: trajetórias (N, T+1); y: preços observados (T+1,)."""
    mae_traj = np.abs(P - y[None, :]).mean(axis=1)
    return {
        "mae": float(mae_traj.mean()),
        "mae_melhor": float(mae_traj.min()),
        "mae_pior": float(mae_traj.max()),
    }


def resumo(df: pd.DataFrame, metricas_lista=("mae",)) -> pd.DataFrame:
    """Média, desvio padrão, nº de repetições e meia-largura do IC 95% (t de Student)."""
    linhas = []
    for (ativo, modelo), g in df.groupby(["ativo", "modelo"], sort=False):
        lin = {"ativo": ativo, "modelo": modelo, "n_rep": len(g)}
        for m in metricas_lista:
            v = g[m].to_numpy()
            dp = v.std(ddof=1) if len(v) > 1 else np.nan
            ic = stats.t.ppf(0.975, len(v) - 1) * dp / np.sqrt(len(v)) if len(v) > 1 else np.nan
            lin[f"{m}_media"], lin[f"{m}_dp"], lin[f"{m}_ic95"] = v.mean(), dp, ic
        linhas.append(lin)
    return pd.DataFrame(linhas)


def testes_pareados(df: pd.DataFrame, pares: dict, metrica: str = "mae") -> pd.DataFrame:
    """Wilcoxon pareado (por repetição) entre modelo e controle, para cada ativo, com correção de Holm."""
    linhas = []
    for (a, b), pergunta in pares.items():
        for ativo in df["ativo"].unique():
            ga = df[(df.ativo == ativo) & (df.modelo == a)].set_index("rep")[metrica]
            gb = df[(df.ativo == ativo) & (df.modelo == b)].set_index("rep")[metrica]
            comuns = ga.index.intersection(gb.index)
            if len(comuns) < 5:
                continue
            x, y = ga.loc[comuns].to_numpy(), gb.loc[comuns].to_numpy()
            dif = x - y
            try:
                p = stats.wilcoxon(x, y).pvalue if np.any(dif != 0) else 1.0
            except ValueError:
                p = np.nan
            linhas.append({"modelo": a, "controle": b, "pergunta": pergunta, "ativo": ativo,
                           "n_rep": len(comuns), f"{metrica}_modelo": x.mean(), f"{metrica}_controle": y.mean(),
                           "dif_%": 100 * dif.mean() / y.mean(),
                           "modelo_melhor_em_%_reps": 100 * np.mean(dif < 0), "p_wilcoxon": p})
    out = pd.DataFrame(linhas)
    if len(out):
        out["p_holm"] = np.nan
        for (a, b), g in out.groupby(["modelo", "controle"], sort=False):   # Holm entre os ativos de cada comparação
            out.loc[g.index, "p_holm"] = holm(g["p_wilcoxon"].to_numpy())
        out["significativo_5%"] = out["p_holm"] < 0.05
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Valores-p ajustados pelo procedimento de Holm."""
    p = np.asarray(p, float)
    ordem = np.argsort(p)
    m = len(p)
    aj = np.empty(m)
    corrente = 0.0
    for k, i in enumerate(ordem):
        corrente = max(corrente, min(1.0, (m - k) * p[i]))
        aj[i] = corrente
    return aj


def tabela_artigo(res: pd.DataFrame, metrica: str = "mae", casas: int = 3) -> pd.DataFrame:
    """Tabela ativos x modelos no formato 'média ± dp'."""
    t = res.copy()
    t["valor"] = t.apply(lambda r: f"{r[f'{metrica}_media']:.{casas}f} ± {r[f'{metrica}_dp']:.{casas}f}", axis=1)
    return t.pivot(index="ativo", columns="modelo", values="valor")
