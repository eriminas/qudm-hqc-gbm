# art-qudm-hqc-gbm

Código e dados do artigo **"Quantum Stochastic Modeling for Financial Monte Carlo: From Quantum Randomness to Uniform Diffusion"** (J. E. da Fonseca, A. A. P. Silva, D. Haro, M. C. de Oliveira).

O trabalho compara, em simulações de Monte Carlo de seis ativos da B3, o Movimento Browniano Geométrico clássico (CGBM) com dois modelos híbridos quântico-clássicos, cujos números aleatórios foram gerados no processador supercondutor **IBM `ibm_marrakesh`**:

| Modelo | Fonte dos números | Distribuição da inovação Z |
|---|---|---|
| **CGBM** | PRNG clássico (PCG64) | Normal N(0,1) |
| **HQC-GBM** | Medições no hardware quântico | Normal, Z = Φ⁻¹((x+½)/2¹⁴) |
| **QUDM** (14 qubits) | Medições no hardware quântico | Uniforme discreta em (−1,1), 16 384 níveis |
| **QUDM** (4 qubits) | 4 bits mais significativos das mesmas medições | Uniforme discreta em (−1,1), 16 níveis |

Os três modelos usam a mesma dinâmica, S<sub>t+1</sub> = S<sub>t</sub> exp[(μ − σ²/2) + σ Z<sub>t</sub>], e os mesmos parâmetros por ativo; diferem apenas em Z<sub>t</sub>.

## Estrutura

```
art-qudm-hqc-gbm/
├── 01_gerar_banco_quantico.ipynb   ← único notebook que usa o hardware IBM (roda uma vez)
├── 02_simulacoes_resultados.ipynb  ← simulações, tabelas, testes e figuras (não usa QPU)
├── 03_sensibilidade_deriva.ipynb   ← análise de sensibilidade da convenção da deriva (não usa QPU)
├── qfinance/
│   ├── dados.py         leitura dos preços, parâmetros (estimação) e série observada (avaliação)
│   ├── quantico.py      token, conexão, circuito, execução em lotes com checkpoint
│   ├── banco.py         XOR e montagem do banco de inteiros de 14 bits
│   ├── diagnostico.py   estatísticas do banco gravadas nos metadados
│   ├── geradores.py     inovações Z de cada modelo  ← único ponto em que os modelos diferem
│   ├── modelos.py       GBM vetorizado (o mesmo para todos os modelos)
│   ├── avaliacao.py     MAE, resumo e testes de Wilcoxon com correção de Holm
│   └── graficos.py      figuras do artigo
├── data/
│   ├── acoes.csv                     preços ajustados (Yahoo Finance)
│   ├── banco_quantico/               números medidos no ibm_marrakesh (notebook 01)
│   └── banco_quantico_aer/           números do AerSimulator (notebook 01, MODO="aer")
└── resultados/                       tabelas e figuras (notebook 02)
    └── sensibilidade_deriva/         MAE e testes com a deriva alternativa (notebook 03)
```

## Dados e protocolo

- **Ativos:** CVC, WEGE, BOVA, TOTS, GOL e MGLU (preços ajustados de fechamento).
- **Estimação de μ e σ:** 02/01/2015 a 29/12/2017 (retornos logarítmicos diários).
- **Avaliação:** os 252 pregões seguintes (02/01/2018 a 10/01/2019), a partir de S₀ = preço de 29/12/2017.
- **Configurações:** 1.000 trajetórias × 20 repetições (primeiros 5.040.000 números do banco) e 10.000 trajetórias × 3 repetições (banco inteiro), com fatias disjuntas em cada repetição.
- **Métrica:** MAE médio das trajetórias em relação ao preço observado.
- **Testes:** Wilcoxon pareado por repetição (1.000 trajetórias) e teste *t* no nível das trajetórias (10.000 trajetórias), com correção de Holm entre os seis ativos.

## Geração dos números no hardware

Circuito de Hadamard e medição em 154 qubits do `ibm_marrakesh` (11 números de 14 bits por *shot*), com XOR de *shots* consecutivos. Foram executados 1.374.546 *shots*, que resultaram em 7.560.003 números, com 378 s de uso da unidade de processamento quântico (plano gratuito da IBM Quantum).

## Como reproduzir

1. Envie a pasta `art-qudm-hqc-gbm` para o Google Drive (`Meu Drive`).
2. Abra `02_simulacoes_resultados.ipynb` no Google Colab e execute todas as células. Ele usa os bancos já incluídos em `data/` e **não precisa de acesso ao hardware**. Os resultados são determinísticos.
3. Opcional: execute `03_sensibilidade_deriva.ipynb` para reproduzir a análise de sensibilidade da deriva (Seção 4.6 do artigo).
4. Para gerar um banco novo no hardware, use `01_gerar_banco_quantico.ipynb` com o token da IBM em **Colab → Secrets → `IBM_QUANTUM_TOKEN`** (nunca no código).

## Saídas do notebook 02

| Pasta / arquivo | Conteúdo |
|---|---|
| `resultados/tabelas_artigo/tab01` a `tab12` | Tabelas do artigo (`.csv` e `.tex`); `_detalhada.csv`: média ± dp, Wilcoxon e Holm |
| `resultados/tabela_mae.csv`, `testes_mae.csv` | MAE médio ± dp por ativo e modelo; testes pareados |
| `resultados/resultados_10000/` | Testes, Tab. 12 com 10.000 trajetórias e figuras |
| `resultados/figuras_fans_en/`, `figuras_fans_en_10000/` | Cones de probabilidade dos seis modelos, por ativo |
| `resultados/figuras/` | Painéis 2×2 no formato das figuras do artigo e MAE por modelo |

## Análise de sensibilidade da deriva (notebook 03)

O notebook 02 usa a dinâmica $S_{t+1} = S_t\exp[(\mu-\sigma^2/2) + \sigma Z_t]$, com $\mu$ igual à média dos log-retornos diários. O notebook 03 repete a mesma análise (mesmos bancos, ativos, períodos, 20 repetições de 1.000 trajetórias, Wilcoxon pareado com correção de Holm) com a deriva $\mu$, sem a correção $-\sigma^2/2$. A única diferença entre os dois é `CONVENCAO_DRIFT = "log"` na configuração. As saídas ficam em `resultados/sensibilidade_deriva/` (`tabela_mae.csv`, `resumo_mae.csv`, `testes_mae.csv`, `mae_por_repeticao.csv`) e não alteram as do notebook 02.
