"""qfinance — modelos estocásticos híbridos quântico-clássicos para simulação de preços.

Código do artigo "Quantum Stochastic Modeling for Financial Monte Carlo: From Quantum
Randomness to Uniform Diffusion".

Módulos
-------
dados        : leitura do CSV, parâmetros (período de estimação) e série observada (avaliação)
quantico     : conexão IBM, circuito, execução em lotes com checkpoint (IBM / Aer / simulado)
banco        : construção e leitura do banco de números quânticos (XOR, inteiros de 14 bits)
diagnostico  : estatísticas do banco gravadas nos metadados
geradores    : inovações Z de cada modelo (CGBM, HQC-GBM, QUDM, QUDM-4q)
modelos      : GBM vetorizado (o mesmo para todos os modelos)
avaliacao    : MAE, resumo estatístico e testes de Wilcoxon com correção de Holm
graficos     : figuras do artigo
"""

__version__ = "1.0.0"
