"""Execução quântica: conexão IBM, circuitos e execução em lotes com checkpoint.

Três modos de execução, com a mesma interface:
  "ibm"      : hardware real via Qiskit Runtime (SamplerV2)
  "aer"      : simulador local Qiskit Aer, pelo MESMO código do modo "ibm" (ensaio gratuito)
  "simulado" : NumPy puro, sem Qiskit (testes rápidos do restante do pipeline)

Os resultados de cada lote são salvos em disco assim que chegam (checkpoint). Se o Colab
desconectar, basta rodar a célula de novo: lotes já salvos são pulados e jobs já enviados
à IBM são recuperados pelo job_id, sem gastar tempo de QPU outra vez.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

# --------------------------------------------------------------------------------------
# Bits <-> arrays
# --------------------------------------------------------------------------------------


def desempacotar(packed: np.ndarray, num_bits: int) -> np.ndarray:
    """Converte o array empacotado do BitArray (uint8, big-endian) em bits ordenados por clbit.

    Retorna array (shots, num_bits) de uint8 em que a coluna i é o clbit i.
    """
    bits = np.unpackbits(packed, axis=-1)[:, -num_bits:]
    return bits[:, ::-1]


def empacotar(bits_por_clbit: np.ndarray) -> np.ndarray:
    """Inverso de `desempacotar` (usado no modo simulado)."""
    big = bits_por_clbit[:, ::-1].astype(np.uint8)
    pad = (-big.shape[1]) % 8
    if pad:
        big = np.concatenate([np.zeros((big.shape[0], pad), np.uint8), big], axis=1)
    return np.packbits(big, axis=-1)


def bits_para_inteiros(bits_por_clbit: np.ndarray, bits_por_numero: int) -> np.ndarray:
    """Agrupa os clbits de cada shot em inteiros de `bits_por_numero` bits.

    O número j de um shot usa os clbits [j*b, (j+1)*b); o clbit j*b é o bit menos significativo.
    Retorna array 1-D (shots * numeros_por_shot,) na ordem shot-a-shot.
    """
    shots, nb = bits_por_clbit.shape
    k = nb // bits_por_numero
    b = bits_por_clbit[:, : k * bits_por_numero].reshape(shots, k, bits_por_numero).astype(np.int64)
    pesos = (1 << np.arange(bits_por_numero, dtype=np.int64))
    return (b * pesos).sum(axis=-1).reshape(-1)


# --------------------------------------------------------------------------------------
# Token e conexão
# --------------------------------------------------------------------------------------


def obter_token(nome: str = "IBM_QUANTUM_TOKEN") -> str:
    """Lê o token dos Secrets do Colab ou de uma variável de ambiente. Nunca do código."""
    try:
        from google.colab import userdata  # type: ignore

        tok = userdata.get(nome)
        if tok:
            return tok
    except Exception:
        pass
    tok = os.environ.get(nome)
    if not tok:
        raise RuntimeError(
            f"Token não encontrado. No Colab: ícone de chave (Secrets) -> adicione '{nome}' "
            f"e ative o acesso para este notebook. Fora do Colab: export {nome}=..."
        )
    return tok


def conectar_ibm(backend_nome: str | None = None, instancia: str | None = None):
    from qiskit_ibm_runtime import QiskitRuntimeService

    kwargs = dict(channel="ibm_quantum_platform", token=obter_token())
    if instancia:
        kwargs["instance"] = instancia
    service = QiskitRuntimeService(**kwargs)
    if backend_nome:
        backend = service.backend(backend_nome)
    else:
        backend = service.least_busy(operational=True, simulator=False)
    return service, backend


def melhores_qubits(backend, n: int) -> list[int]:
    """Escolhe os n qubits físicos com menor erro de leitura (calibração atual do backend)."""
    erros = {}
    try:
        tgt = backend.target
        for (q,), props in tgt["measure"].items():
            erros[q] = props.error if (props is not None and props.error is not None) else 1.0
    except Exception:
        erros = {q: 0.0 for q in range(backend.num_qubits)}
    ordem = sorted(erros, key=lambda q: erros[q])
    if len(ordem) < n:
        raise ValueError(f"O backend tem {len(ordem)} qubits; são necessários {n}.")
    return sorted(ordem[:n])


# --------------------------------------------------------------------------------------
# Circuitos
# --------------------------------------------------------------------------------------


def circuito_uniforme(n_qubits: int):
    """Hadamard em todos os qubits + medição: n bits aleatórios por shot."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    q, c = QuantumRegister(n_qubits, "q"), ClassicalRegister(n_qubits, "c")
    qc = QuantumCircuit(q, c, name="uniforme")
    qc.h(q)
    qc.measure(q, c)
    return qc


def transpilar(circ, backend, layout: list[int] | None = None, nivel: int = 3):
    try:
        from qiskit.transpiler import generate_preset_pass_manager
    except ImportError:  # Qiskit < 1.3
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=nivel, backend=backend, initial_layout=layout)
    return pm.run(circ)


# --------------------------------------------------------------------------------------
# Execução em lotes com checkpoint
# --------------------------------------------------------------------------------------


@dataclass
class Executor:
    """Envia um circuito em lotes e guarda os bits brutos (empacotados) em disco."""

    modo: str                                   # "ibm" | "aer" | "simulado"
    pasta: Path
    circuito_isa: object = None                 # circuito já transpilado (ibm/aer)
    backend: object = None
    service: object = None
    simulador: Callable[[int, np.random.Generator], np.ndarray] | None = None  # modo simulado
    num_bits: int = 0
    semente_simulado: int = 12345
    max_pendentes: int = 3
    intervalo_consulta: float = 15.0
    _estado: dict = field(default_factory=dict)

    # ---------------- estado em disco ----------------
    def _arq_estado(self) -> Path:
        return self.pasta / "estado.json"

    def _carregar_estado(self):
        self.pasta.mkdir(parents=True, exist_ok=True)
        if self._arq_estado().exists():
            self._estado = json.loads(self._arq_estado().read_text())
        else:
            self._estado = {"lotes": {}}

    def _salvar_estado(self):
        self._arq_estado().write_text(json.dumps(self._estado, indent=2))

    def _arq_lote(self, i: int) -> Path:
        return self.pasta / f"lote_{i:04d}.npz"

    def lote_pronto(self, i: int) -> bool:
        return self._arq_lote(i).exists()

    # ---------------- sampler ----------------
    def _sampler(self):
        if self.modo == "ibm":
            from qiskit_ibm_runtime import SamplerV2

            return SamplerV2(mode=self.backend)
        if self.modo == "aer":
            try:
                from qiskit_ibm_runtime import SamplerV2
                from qiskit_aer import AerSimulator

                return SamplerV2(mode=AerSimulator())
            except Exception:
                from qiskit_aer.primitives import SamplerV2 as AerSampler

                return AerSampler()
        raise ValueError(self.modo)

    @staticmethod
    def _extrair(resultado) -> tuple[np.ndarray, int]:
        ba = resultado[0].data.c
        packed = np.asarray(ba.array, dtype=np.uint8).reshape(-1, ba.array.shape[-1])
        nb = int(ba.num_bits)
        # verificação de orientação dos bits (uma vez por lote, em poucos shots)
        try:
            ref = np.asarray(ba.to_bool_array(order="little"), dtype=np.uint8).reshape(-1, nb)[:16]
            if not np.array_equal(ref, desempacotar(packed[:16], nb)):
                raise RuntimeError("Ordem dos bits do BitArray diferente da esperada.")
        except AttributeError:
            pass
        return packed, nb

    @staticmethod
    def _uso(job) -> float | None:
        for f in (lambda: job.usage(), lambda: job.metrics()["usage"]["quantum_seconds"]):
            try:
                v = f()
                if v:
                    return float(v)
            except Exception:
                pass
        return None

    def _gravar(self, i: int, packed: np.ndarray, nb: int, uso: float | None, job_id: str | None):
        np.savez_compressed(self._arq_lote(i), packed=packed, num_bits=nb)
        info = self._estado["lotes"].setdefault(str(i), {})
        info.update({"shots": int(packed.shape[0]), "uso_qpu_s": uso, "job_id": job_id,
                     "concluido_em": time.strftime("%Y-%m-%d %H:%M:%S")})
        self._salvar_estado()

    # ---------------- execução ----------------
    def executar(self, plano: list[int], verbose: bool = True) -> list[Path]:
        """Executa todos os lotes do plano (lista de nº de shots por lote)."""
        self._carregar_estado()
        plano = list(map(int, plano))
        antigo = self._estado.get("plano") or []
        # executar só um prefixo do plano (ex.: calibração) não pode encolher o plano salvo
        if not (len(antigo) > len(plano) and antigo[:len(plano)] == plano):
            self._estado["plano"] = plano
        self._estado["modo"] = self.modo
        if self.backend is not None:
            self._estado["backend"] = getattr(self.backend, "name", str(self.backend))
        self._salvar_estado()

        faltam = [i for i in range(len(plano)) if not self.lote_pronto(i)]
        if verbose:
            print(f"[{self.pasta.name}] {len(plano)} lotes no plano; {len(plano) - len(faltam)} já salvos.")

        if self.modo == "simulado":
            for i in faltam:
                rng = np.random.default_rng([self.semente_simulado, i])
                packed = self.simulador(plano[i], rng)
                self._gravar(i, packed, self.num_bits, None, None)
            return [self._arq_lote(i) for i in range(len(plano))]

        sampler = self._sampler()
        pendentes: dict[int, object] = {}

        # recupera jobs já enviados (IBM) em execuções anteriores
        if self.modo == "ibm":
            for i in faltam:
                jid = self._estado["lotes"].get(str(i), {}).get("job_id")
                if jid:
                    pendentes[i] = self.service.job(jid)
                    if verbose:
                        print(f"  lote {i}: recuperando job {jid}")

        fila = [i for i in faltam if i not in pendentes]
        while fila or pendentes:
            while fila and len(pendentes) < (self.max_pendentes if self.modo == "ibm" else 1):
                i = fila.pop(0)
                job = sampler.run([(self.circuito_isa,)], shots=int(plano[i]))
                jid = job.job_id() if callable(getattr(job, "job_id", None)) else None
                self._estado["lotes"].setdefault(str(i), {})["job_id"] = jid
                self._salvar_estado()
                pendentes[i] = job
                if verbose:
                    print(f"  lote {i}: enviado ({plano[i]:,} shots) job={jid}")

            concluidos = []
            for i, job in pendentes.items():
                st = str(job.status()) if self.modo == "ibm" else "DONE"
                if "DONE" in st:
                    packed, nb = self._extrair(job.result())
                    uso = self._uso(job) if self.modo == "ibm" else None
                    self._gravar(i, packed, nb, uso, self._estado["lotes"][str(i)].get("job_id"))
                    concluidos.append(i)
                    if verbose:
                        extra = f", QPU {uso:.1f}s" if uso else ""
                        print(f"  lote {i}: concluído ({packed.shape[0]:,} shots{extra})")
                elif "ERROR" in st or "CANCELLED" in st:
                    msg = job.error_message() if hasattr(job, "error_message") else st
                    # permite reenviar numa próxima execução
                    self._estado["lotes"][str(i)]["job_id"] = None
                    self._salvar_estado()
                    raise RuntimeError(f"Lote {i} falhou ({st}): {msg}. Rode a célula de novo para reenviar.")
            for i in concluidos:
                pendentes.pop(i)
            if pendentes and not concluidos:
                time.sleep(self.intervalo_consulta)
        return [self._arq_lote(i) for i in range(len(plano))]

    def uso_total(self) -> float:
        self._carregar_estado()
        return float(sum((v.get("uso_qpu_s") or 0.0) for v in self._estado["lotes"].values()))

    def carregar_bits(self) -> np.ndarray:
        """Concatena os lotes salvos -> bits (shots, num_bits) ordenados por clbit."""
        self._carregar_estado()
        partes = []
        for i in range(len(self._estado.get("plano", []))):
            z = np.load(self._arq_lote(i))
            partes.append(desempacotar(z["packed"], int(z["num_bits"])))
        return np.concatenate(partes, axis=0)


def planejar_lotes(total_shots: int, lote: int, primeiro: int | None = None) -> list[int]:
    """Divide o total em lotes; `primeiro` (opcional) cria um lote inicial menor, usado para calibrar."""
    plano = []
    resto = int(total_shots)
    if primeiro:
        p = min(primeiro, resto)
        plano.append(p)
        resto -= p
    while resto > 0:
        s = min(lote, resto)
        plano.append(s)
        resto -= s
    return plano


def planejar_continuacao(pasta: Path, total_shots: int, lote: int, primeiro: int | None = None) -> list[int]:
    """Como `planejar_lotes`, mas preserva o plano já salvo em `pasta`.

    Permite AUMENTAR o banco depois (por exemplo, mais repetições numa nova janela de 28 dias):
    os lotes antigos são mantidos e reaproveitados; só a diferença vira lotes novos.
    """
    arq = Path(pasta) / "estado.json"
    if not arq.exists():
        return planejar_lotes(total_shots, lote, primeiro)
    antigo = list(json.loads(arq.read_text()).get("plano", []))
    if not antigo:
        return planejar_lotes(total_shots, lote, primeiro)
    falta = int(total_shots) - sum(antigo)
    if falta <= 0:
        return antigo           # o banco já tem o suficiente (ou mais)
    return antigo + planejar_lotes(falta, lote)
