"""Leitura dos preços, estimação de parâmetros (treino) e série observada (teste)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DadosAtivo:
    nome: str
    retornos_treino: np.ndarray   # log-retornos diários do período de treino
    mu: float                     # média dos log-retornos (treino)
    sigma: float                  # desvio padrão dos log-retornos (treino)
    s0: float                     # último preço do treino (ponto de partida)
    data_s0: pd.Timestamp
    observado: np.ndarray         # preços observados: s0 + T dias seguintes (T+1 pontos)
    datas_obs: pd.DatetimeIndex


def carregar_precos(caminho_csv: str) -> pd.DataFrame:
    df = pd.read_csv(caminho_csv)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").set_index("Date")


def preparar_ativo(precos: pd.DataFrame, ativo: str, treino: tuple[str, str], T: int) -> DadosAtivo:
    """Mesma convenção dos notebooks originais:
    - treino: preços entre treino[0] e treino[1]; log-retornos diários;
    - mu = média dos log-retornos, sigma = desvio padrão (ddof=1, como no pandas);
    - S0 = último preço do treino;
    - observado = S0 e os T pregões seguintes (T+1 pontos), sem usar dados do treino na avaliação.
    """
    serie = precos[ativo].dropna()
    tr = serie.loc[treino[0]:treino[1]]
    r = np.log(tr / tr.shift(1)).dropna().to_numpy()
    data_s0 = tr.index[-1]
    pos = serie.index.get_loc(data_s0)
    obs = serie.iloc[pos:pos + T + 1]
    if len(obs) < T + 1:
        raise ValueError(f"{ativo}: só há {len(obs)} pontos após {data_s0.date()}, são necessários {T + 1}.")
    return DadosAtivo(
        nome=ativo,
        retornos_treino=r,
        mu=float(np.mean(r)),
        sigma=float(np.std(r, ddof=1)),
        s0=float(tr.iloc[-1]),
        data_s0=data_s0,
        observado=obs.to_numpy(dtype=float),
        datas_obs=obs.index,
    )
