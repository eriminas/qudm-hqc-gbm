"""Figuras do artigo (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CORES = {"CGBM": "#4C72B0", "HQC-GBM": "#55A868", "QUDM": "#C44E52", "QUDM-4q": "#DD8452",
         "HQC-GBM [Aer]": "#8C8C8C", "QUDM [Aer]": "#8C8C8C"}


# --------------------------------------------------------------------------------------
# Resumo do MAE por ativo e modelo
# --------------------------------------------------------------------------------------


def barras_mae(res: pd.DataFrame, pasta: Path | None = None, idioma: str = "en"):
    """MAE médio por ativo e modelo, com IC 95% entre repetições."""
    ativos = list(dict.fromkeys(res["ativo"]))
    modelos = list(dict.fromkeys(res["modelo"]))
    largura = 0.8 / len(modelos)
    fig, ax = plt.subplots(figsize=(1.6 * len(ativos) + 3, 4.5))
    x = np.arange(len(ativos))
    for k, mod in enumerate(modelos):
        g = res[res.modelo == mod].set_index("ativo").reindex(ativos)
        ax.bar(x + (k - len(modelos) / 2 + 0.5) * largura, g["mae_media"], largura,
               yerr=g["mae_ic95"], capsize=2, color=CORES.get(mod, None), label=mod,
               hatch="//" if "[Aer]" in mod else None, edgecolor="white" if "[Aer]" in mod else None)
    ax.set_xticks(x)
    ax.set_xticklabels(ativos)
    ax.set_ylabel("MAE")
    ax.set_title("Mean MAE per asset and model (95% CI across runs)" if idioma == "en"
                 else "MAE médio por ativo e modelo (IC 95% entre repetições)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / "resumo_mae.png", dpi=150)
    return fig


# --------------------------------------------------------------------------------------
# Painel 2x2 no formato das figuras do artigo original
# --------------------------------------------------------------------------------------

ROTULOS = {
    "en": {"a": "(a) Best and worst simulations", "b": "(b) MAE distribution",
           "c": "(c) Probability cone", "d": "(d) Simulated trajectories",
           "real": "Real price", "best": "Best simulation", "worst": "Worst simulation",
           "mae": "MAE", "freq": "Frequency", "date": "Date", "price": "Price (R$)", "median": "Median",
           "i90": "90% interval", "i50": "50% interval", "s0": "Initial price", "step": "Time steps",
           "titulo": "{modelo} — {ativo} ({n} simulations)"},
    "pt": {"a": "(a) Melhor e pior simulação", "b": "(b) Distribuição do MAE",
           "c": "(c) Cone de probabilidade", "d": "(d) Trajetórias simuladas",
           "real": "Preço real", "best": "Melhor simulação", "worst": "Pior simulação",
           "mae": "MAE", "freq": "Frequência", "date": "Data", "price": "Preço (R$)", "median": "Mediana",
           "i90": "Intervalo 90%", "i50": "Intervalo 50%", "s0": "Preço inicial", "step": "Passos (dias)",
           "titulo": "{modelo} — {ativo} ({n} simulações)"},
}


def painel_artigo(ativo: str, modelo: str, datas, y: np.ndarray, P: np.ndarray, pasta: Path | None = None,
                  idioma: str = "en", max_linhas: int = 1000):
    """Reproduz o painel das figuras do artigo: (a) melhor/pior, (b) histograma do MAE,
    (c) cone de probabilidade, (d) todas as trajetórias."""
    L = ROTULOS[idioma]
    mae = np.abs(P - y[None, :]).mean(axis=1)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))

    ax = axs[0, 0]
    ax.plot(datas, y, color="green", lw=2, label=L["real"])
    ax.plot(datas, P[mae.argmin()], "--", color="blue", label=f"{L['best']} (MAE {mae.min():.3f})")
    ax.plot(datas, P[mae.argmax()], "--", color="red", label=f"{L['worst']} (MAE {mae.max():.3f})")
    ax.scatter([datas[0]], [y[0]], color="black", s=40, zorder=5)
    ax.set_title(L["a"]); ax.set_xlabel(L["date"]); ax.set_ylabel(L["price"])
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.tick_params(axis="x", labelrotation=30)

    ax = axs[0, 1]
    ax.hist(mae, bins=30, edgecolor="black", color=CORES.get(modelo, "gray"), alpha=0.8)
    ax.axvline(mae.mean(), color="black", ls="--", lw=1.2, label=f"{'Mean' if idioma == 'en' else 'Média'} = {mae.mean():.3f}")
    ax.set_title(L["b"]); ax.set_xlabel(L["mae"]); ax.set_ylabel(L["freq"])
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[1, 0]
    t = np.arange(P.shape[1])
    q = np.percentile(P, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(t, q[0], q[4], alpha=0.2, label=L["i90"])
    ax.fill_between(t, q[1], q[3], alpha=0.4, label=L["i50"])
    ax.plot(t, q[2], color="black", lw=2, label=L["median"])
    ax.plot(t, y, color="green", lw=1.2, label=L["real"])
    ax.set_title(L["c"]); ax.set_xlabel(L["step"]); ax.set_ylabel(L["price"])
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axs[1, 1]
    sel = P[: max_linhas]
    ax.plot(t, sel.T, lw=0.5, alpha=0.3)
    ax.axhline(y[0], color="black", ls="--", label=L["s0"])
    ax.set_title(L["d"]); ax.set_xlabel(L["step"]); ax.set_ylabel(L["price"])
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle(L["titulo"].format(modelo=modelo, ativo=ativo, n=P.shape[0]), fontsize=13)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / f"painel_{ativo}_{modelo.replace('/', '_').replace(' ', '_').replace('[', '').replace(']', '')}_{P.shape[0]}.png", dpi=150)
    return fig



# --------------------------------------------------------------------------------------
# Cones de probabilidade dos seis modelos (3 linhas x 2 colunas)
# --------------------------------------------------------------------------------------

# (modelo, banco, título do painel): preenchido linha a linha
PAINEIS_CONES = [
    ("CGBM", "hw", "CGBM (classical PRNG)"),
    ("QUDM-4q", "hw", "QUDM, 4 qubits (IBM quantum hardware)"),
    ("HQC-GBM", "hw", "HQC-GBM (IBM quantum hardware)"),
    ("QUDM", "hw", "QUDM, 14 qubits (IBM quantum hardware)"),
    ("HQC-GBM", "aer", "HQC-GBM (AerSimulator)"),
    ("QUDM", "aer", "QUDM, 14 qubits (AerSimulator)"),
]


def cones_probabilidade(ativo: str, datas, y: np.ndarray, trajetorias: dict, n_traj: int,
                        rep: int = 0, pasta: Path | None = None):
    """Faixas de 50% e 90% e mediana das trajetórias simuladas, com o preço observado.

    trajetorias: dict {(modelo, banco): P}, com banco em {"hw", "aer"} e P de forma (N, T+1).
    """
    ordinal = {0: "first", 1: "second", 2: "third"}.get(rep, f"run {rep + 1}")
    fig, axs = plt.subplots(3, 2, figsize=(11, 11), sharex=True, sharey=True)
    for ax, (mod, chave, titulo) in zip(axs.flat, PAINEIS_CONES):
        P = trajetorias.get((mod, chave))
        if P is None:
            ax.axis("off")
            ax.set_title(f"{titulo}\n(no bank available)", fontsize=10)
            continue
        cor = CORES[mod] if chave == "hw" else "#8C8C8C"
        q = np.percentile(P, [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(datas, q[0], q[4], color=cor, alpha=0.18, lw=0, label="90% band")
        ax.fill_between(datas, q[1], q[3], color=cor, alpha=0.38, lw=0, label="50% band")
        ax.plot(datas, q[2], color=cor, lw=1.4, label="Median")
        ax.plot(datas, y, color="black", lw=1.3, label="Observed price")
        mae = np.abs(P - y[None, :]).mean(axis=1).mean()
        ax.set_title(f"{titulo}\nMAE = {mae:.3f}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("Price (BRL)")
    for ax in axs[-1, :]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.set_xlabel("Date")
    fig.suptitle(f"{ativo}: 50% and 90% probability bands of the simulated prices\n"
                 f"Results of the {ordinal} run with {n_traj:,} trajectories per model", fontsize=12)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / f"fans_{ativo}.png", dpi=200)
        fig.savefig(pasta / f"fans_{ativo}.pdf")
    return fig


# --------------------------------------------------------------------------------------
# 10.000 trajetórias: melhoria sobre o CGBM com IC 95% e distribuição do MAE por trajetória
# --------------------------------------------------------------------------------------


def melhoria_com_ic(comparacoes: list[tuple[str, pd.DataFrame]], titulo: str, pasta: Path | None = None,
                    arquivo: str = "melhoria.png"):
    """comparacoes: lista de (modelo, tabela) com colunas Stock, MAE (CGBM), Improvement (%),
    IC95 dif. inf., IC95 dif. sup. e p (Holm)."""
    fig, axs = plt.subplots(1, len(comparacoes), figsize=(5.2 * len(comparacoes), 4), squeeze=False)
    for ax, (mod, df) in zip(axs[0], comparacoes):
        base = df["MAE (CGBM)"].to_numpy()
        melhoria = df["Improvement (%)"].to_numpy()
        erro = 100 * (df["IC95 dif. sup."] - df["IC95 dif. inf."]).to_numpy() / 2 / base
        ax.bar(df["Stock"], melhoria, yerr=erro, capsize=4, color=CORES.get(mod, "gray"), alpha=0.85)
        ax.axhline(0, color="black", lw=0.8)
        topo = np.maximum(melhoria + erro, 0)
        folga = 0.04 * (topo.max() - min((melhoria - erro).min(), 0) + 1e-9)
        for i, p in enumerate(df["p (Holm)"]):
            ax.text(i, topo[i] + folga, "*" if p < 0.05 else "n.s.", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(top=topo.max() + 4 * folga)
        ax.set_title(f"{mod} vs CGBM")
        ax.set_ylabel("Improvement over CGBM (%)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(titulo, fontsize=12)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / arquivo, dpi=150)
    return fig


def boxplot_mae(mae_traj: dict, ativos: list[str], modelos: list[str], titulo: str,
                pasta: Path | None = None, arquivo: str = "boxplot_mae.png"):
    """mae_traj: dict {(modelo, ativo): array com o MAE de cada trajetória}."""
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, a in zip(axs.ravel(), ativos):
        dados_box = [mae_traj[(m, a)] for m in modelos]
        bp = ax.boxplot(dados_box, showfliers=False, patch_artist=True, widths=0.6)
        for caixa, m in zip(bp["boxes"], modelos):
            caixa.set_facecolor(CORES.get(m, "gray"))
            caixa.set_alpha(0.7)
        ax.plot(range(1, len(modelos) + 1), [x.mean() for x in dados_box], "kD", ms=5, label="Mean")
        ax.set_xticks(range(1, len(modelos) + 1))
        ax.set_xticklabels(modelos, rotation=25, fontsize=8)
        ax.set_title(a)
        ax.set_ylabel("MAE per trajectory")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(titulo, fontsize=12)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / arquivo, dpi=150)
    return fig


# --------------------------------------------------------------------------------------
# Distribuições das inovações obtidas do banco quântico
# --------------------------------------------------------------------------------------


def distribuicoes_banco(banco_uniforme: np.ndarray, pasta: Path | None = None, n_max: int = 1_000_000):
    """A partir do MESMO banco quântico, as inovações Z de cada modelo:
    QUDM (uniforme, 14 qubits), QUDM-4q (uniforme, 16 níveis) e HQC-GBM (normal via Phi^-1)."""
    from scipy.stats import norm
    from .geradores import u_para_normal, u_para_uniforme
    x = banco_uniforme[:n_max]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    axs[0].hist(u_para_uniforme(x), bins=100, density=True, color=CORES["QUDM"], alpha=0.8)
    axs[0].axhline(0.5, color="black", lw=1, ls="--", label="U(-1,1)")
    axs[0].set_title("QUDM (14 qubits): Z = 2(x+½)/2¹⁴ − 1")
    axs[1].hist(u_para_uniforme(x >> 10, 16), bins=np.linspace(-1, 1, 33), density=True,
                color=CORES["QUDM-4q"], alpha=0.8)
    axs[1].set_title("QUDM (4 qubits): 16 levels")
    g = np.linspace(-4.5, 4.5, 300)
    axs[2].hist(u_para_normal(x), bins=120, density=True, color=CORES["HQC-GBM"], alpha=0.8)
    axs[2].plot(g, norm.pdf(g), color="black", lw=1.2, label="N(0,1)")
    axs[2].set_title("HQC-GBM: Z = Φ⁻¹((x+½)/2¹⁴)")
    for ax in (axs[0], axs[2]):
        ax.legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("Innovations obtained from the same quantum bank: uniform (QUDM) and normal (HQC-GBM)",
                 fontsize=12)
    fig.tight_layout()
    if pasta:
        fig.savefig(pasta / "distribuicoes_QUDM_HQC.png", dpi=150)
    return fig
