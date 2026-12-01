"""Bancos de números quânticos: construção (a partir dos bits brutos) e leitura.

Arquivos gerados em data/banco_quantico/:
  uniforme_14b.npy            inteiros 0..16383 (um por incremento), usados por HQC-GBM, QUDM e QUDM-4q
  uniforme_meta.json          metadados da geração (backend, data, shots, XOR, tempo de QPU, estatísticas)
  brutos/...                  bits brutos de cada lote (checkpoint; podem ser apagados no fim)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import diagnostico as dg
from .quantico import bits_para_inteiros, empacotar

BITS_UNIFORME = 14


# --------------------------------------------------------------------------------------
# Simuladores NumPy (modo "simulado")
# --------------------------------------------------------------------------------------


def simulador_uniforme(num_bits: int, prob_um: float = 0.5):
    def f(shots: int, rng: np.random.Generator) -> np.ndarray:
        bits = (rng.random((shots, num_bits)) < prob_um).astype(np.uint8)
        return empacotar(bits)
    return f


# --------------------------------------------------------------------------------------
# Construção
# --------------------------------------------------------------------------------------


def aplicar_xor(bits: np.ndarray) -> np.ndarray:
    """XOR de shots consecutivos (2k, 2k+1): reduz o viés de cada bit de eps para ~2*eps^2."""
    n = bits.shape[0] // 2 * 2
    return bits[0:n:2] ^ bits[1:n:2]


def construir_banco_uniforme(bits: np.ndarray, pasta: Path, usar_xor: bool, meta_extra: dict) -> dict:
    pasta.mkdir(parents=True, exist_ok=True)
    diag = {"bruto": dg.resumo_bits(bits)}
    if usar_xor:
        bits = aplicar_xor(bits)
        diag["apos_xor"] = dg.resumo_bits(bits)
    ints = bits_para_inteiros(bits, BITS_UNIFORME).astype(np.uint16)
    diag["inteiros_14b"] = dg.resumo_inteiros(ints, 2**BITS_UNIFORME)
    np.save(pasta / "uniforme_14b.npy", ints)
    meta = {"criado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "n_numeros": int(ints.size),
            "bits_por_numero": BITS_UNIFORME, "xor": bool(usar_xor), **meta_extra, "diagnostico": diag}
    (pasta / "uniforme_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    return meta


# --------------------------------------------------------------------------------------
# Leitura
# --------------------------------------------------------------------------------------


def carregar_uniforme(pasta: Path):
    ints = np.load(pasta / "uniforme_14b.npy")
    meta = json.loads((pasta / "uniforme_meta.json").read_text())
    return ints, meta
