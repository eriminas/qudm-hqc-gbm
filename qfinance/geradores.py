"""Inovações Z de cada modelo. É o ÚNICO lugar em que os modelos diferem.

Todos recebem a repetição r e devolvem Z com forma (n_traj, T), consumido pelo mesmo GBM
(qfinance/modelos.py).

| Modelo   | Fonte                       | Distribuição de Z                                   |
|----------|-----------------------------|-----------------------------------------------------|
| CGBM     | PRNG clássico (PCG64)       | Normal N(0,1)                                        |
| HQC-GBM  | banco quântico, 14 bits     | Normal, pela transformação inversa Phi^-1((x+1/2)/2^14) |
| QUDM     | banco quântico, 14 bits     | Uniforme discreta em (-1,1), 16384 níveis           |
| QUDM-4q  | 4 bits do banco quântico    | Uniforme discreta em (-1,1), 16 níveis              |

Os mapeamentos usam o ponto médio (x + 1/2)/N, o que dá média exatamente 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

N14 = 2**14
CODIGOS = {"CGBM": 1}          # identifica o fluxo do PRNG: semente = [semente, código, repetição]
MODELOS_DISPONIVEIS = ["CGBM", "HQC-GBM", "QUDM", "QUDM-4q"]
PARES_CONTROLE = {  # (modelo, controle) -> pergunta respondida
    ("HQC-GBM", "CGBM"): "HQC-GBM x CGBM: efeito da fonte quântica no GBM",
    ("QUDM", "CGBM"): "QUDM x CGBM: efeito da difusão uniforme",
    ("QUDM-4q", "CGBM"): "QUDM (4 qubits) x CGBM",
    ("QUDM-4q", "QUDM"): "QUDM: 4 x 14 qubits",
}


def u_para_normal(x: np.ndarray, n: int = N14) -> np.ndarray:
    return norm.ppf((x.astype(np.float64) + 0.5) / n)


def u_para_uniforme(x: np.ndarray, n: int = N14) -> np.ndarray:
    return 2.0 * (x.astype(np.float64) + 0.5) / n - 1.0


@dataclass
class Geradores:
    n_traj: int
    T: int
    banco_uniforme: np.ndarray | None = None      # inteiros 0..16383 medidos no hardware (ou no Aer)
    semente: int = 2026
    antiteticas: bool = False                     # desativado em todos os experimentos do artigo

    def _rng(self, modelo: str, r: int) -> np.random.Generator:
        return np.random.default_rng([self.semente, CODIGOS[modelo], r])

    def _n_base(self) -> int:
        return self.n_traj // 2 if self.antiteticas else self.n_traj

    def reps_disponiveis(self, modelo: str) -> int | None:
        """Quantas repetições o banco comporta (None = ilimitado, modelo clássico)."""
        if modelo in ("HQC-GBM", "QUDM", "QUDM-4q"):
            return 0 if self.banco_uniforme is None else self.banco_uniforme.size // (self._n_base() * self.T)
        return None

    def _fatia(self, banco: np.ndarray, r: int) -> np.ndarray:
        bloco = self._n_base() * self.T
        if (r + 1) * bloco > banco.size:
            raise ValueError(f"Banco insuficiente para a repetição {r} ({banco.size:,} números).")
        return banco[r * bloco:(r + 1) * bloco].reshape(self._n_base(), self.T)

    def _espelhar_inteiros(self, x: np.ndarray, n: int) -> np.ndarray:
        # antitética para uniformes discretas: x -> n-1-x  (equivale a Z -> -Z)
        return np.concatenate([x, (n - 1) - x], axis=0) if self.antiteticas else x

    def _espelhar(self, z: np.ndarray) -> np.ndarray:
        return np.concatenate([z, -z], axis=0) if self.antiteticas else z

    def gerar(self, modelo: str, r: int, ativo: str | None = None) -> np.ndarray:
        nb, T = self._n_base(), self.T
        if modelo == "CGBM":
            return self._espelhar(self._rng(modelo, r).standard_normal((nb, T)))
        if modelo == "HQC-GBM":
            return u_para_normal(self._espelhar_inteiros(self._fatia(self.banco_uniforme, r), N14))
        if modelo == "QUDM":
            return u_para_uniforme(self._espelhar_inteiros(self._fatia(self.banco_uniforme, r), N14))
        if modelo == "QUDM-4q":
            x4 = self._fatia(self.banco_uniforme, r) >> 10          # 4 bits mais significativos
            return u_para_uniforme(self._espelhar_inteiros(x4, 16), 16)
        raise ValueError(f"Modelo desconhecido: {modelo}")
