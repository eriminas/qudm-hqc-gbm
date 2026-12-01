"""GBM discretizado — idêntico para todos os modelos; só as inovações Z mudam."""

from __future__ import annotations

import numpy as np


def simular_gbm(s0: float, mu: float, sigma: float, Z: np.ndarray, convencao_drift: str = "artigo") -> np.ndarray:
    """S_{t+1} = S_t * exp(drift + sigma * Z_t),  dt = 1 dia.

    convencao_drift:
      "artigo" : drift = mu - sigma^2/2  (convenção dos notebooks e do artigo)
      "log"    : drift = mu              (mu já é a média dos LOG-retornos; ver README)

    Retorna preços (n_traj, T+1), com a coluna 0 igual a S0.
    """
    drift = mu - 0.5 * sigma**2 if convencao_drift == "artigo" else mu
    inc = drift + sigma * Z
    logp = np.concatenate([np.zeros((Z.shape[0], 1)), np.cumsum(inc, axis=1)], axis=1)
    return s0 * np.exp(logp)
