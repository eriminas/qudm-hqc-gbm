"""Estatísticas do banco de números gerado no hardware (gravadas em uniforme_meta.json).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def vies_por_qubit(bits: np.ndarray, bloco: int = 200_000) -> np.ndarray:
    """Frequência de '1' em cada coluna (clbit). Ideal: 0,5."""
    soma = np.zeros(bits.shape[1], dtype=np.int64)
    for i in range(0, bits.shape[0], bloco):
        soma += bits[i:i + bloco].sum(axis=0, dtype=np.int64)
    return soma / bits.shape[0]


def resumo_bits(bits: np.ndarray) -> dict:
    f1 = vies_por_qubit(bits)
    return {
        "shots": int(bits.shape[0]), "bits_por_shot": int(bits.shape[1]),
        "freq1_media": float(f1.mean()), "freq1_min": float(f1.min()), "freq1_max": float(f1.max()),
        "vies_max_abs": float(np.abs(f1 - 0.5).max()),
        "freq1_por_clbit": f1.round(5).tolist(),
    }


def resumo_inteiros(ints: np.ndarray, n_valores: int) -> dict:
    cont = np.bincount(ints.astype(np.int64), minlength=n_valores)
    chi2, p = stats.chisquare(cont)
    u = (ints + 0.5) / n_valores
    return {"n": int(ints.size), "qui2": float(chi2), "qui2_p": float(p),
            "valores_nunca_sorteados": int((cont == 0).sum()),
            "media_U": float(u.mean()), "var_U": float(u.var()),
            "autocorr_lag1": float(np.corrcoef(u[:-1], u[1:])[0, 1]) if u.size > 2 else float("nan")}
