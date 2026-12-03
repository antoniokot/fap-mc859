# MS-FAP - Minimum Span Frequency Assignment Problem

## Introdução

Essa primeira implementação foi feita em cima das instâncias disponíveis pelo modelo [Filadélfia](https://fap.zib.de/problems/Philadelphia/)

## Comparação entre Coloração Clássica e MS-FAP

- V = células (vértices);
- Existe aresta (u,v) ∈ E sempre que delta_matrix[u,v] > 0 (há conflito de interferência);
- O peso w(u,v) = delta_matrix[u,v] é a separação mínima exigida entre as frequências de u e v

| Coloração Clássica | MS-FAP |
| :--- | :---: |
|  1 cor por vértice  | m(v) frequências por célula (multicoloração) |
| Vértices adjacentes devem ter cores diferentes | Vértices adjacentes -> abs(f - g) >= d_uv (T-Coloring) |
| Minimizar o número de cores | Minimizar z_max = maior frequência usada |

## Como rodar

### Dependências

O projeto usa Python 3 e as seguintes bibliotecas:

- [`numpy`](https://numpy.org/);
- [`PySCIPOpt`](https://github.com/scipopt/PySCIPOpt);
- [SCIP](https://www.scipopt.org/);
- [`pandas`](https://pandas.pydata.org/) e [`matplotlib`](https://matplotlib.org/) --
  usadas só por `plot_benchmark_results.py`, não pelos demais arquivos executáveis.

Recomenda-se criar um ambiente virtual antes de instalar as dependências:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pyscipopt pandas matplotlib
```

A instalação do `pyscipopt` requer que o SCIP esteja disponível no sistema.

### Arquivos executáveis

Todos os comandos abaixo devem ser rodados a partir da raiz do repositório.

- **Formulação padrão de PLI (`ms-fap.py`)**: implementa o modelo baseado na variável
  `z_max`. É interativo: pede o nome da instância, o limite de tempo (em segundos) e uma
  estimativa inicial de span.

  ```bash
  python3 ms-fap.py
  ```

- **Formulação de Giortzis \& Turner (`ms-fap-giortzis-turner.py`)**: implementa o modelo
  alternativo, baseado nas variáveis binárias `u_f`, com heurística construtiva e warm start
  automáticos. Também é interativo: pede o nome da instância e o limite de tempo.

  ```bash
  python3 ms-fap-giortzis-turner.py
  ```

- **Força bruta (`brute-force-ms-fap.py`)**: resolve o MS-FAP por backtracking simples, sem
  depender do SCIP. Também é interativo: pede o nome da instância.

  ```bash
  python3 brute-force-ms-fap.py
  ```

  Em todos os casos, o nome da instância deve ser um dos listados em `AVAILABLE_INSTANCES` (`instances.py`): as pequenas `SP1`-`SP4`, as intermediárias `MP1`-`MP2` ou as grandes `P1`-`P9`.

- **Coleta de métricas (`benchmark_metrics.py`)**: roda uma ou mais formulações sobre uma
  ou mais instâncias e grava os resultados em `summary.csv` (métricas agregadas) e
  `history_<formulação>_<instância>.csv` (evolução de dual/primal bound ao longo do tempo). Diferente dos três arquivos acima, não é interativo: os parâmetros são passados por linha de comando.

  ```bash
  python3 benchmark_metrics.py --instances SP1 MP1 MP2 \
    --formulations padrao giortzis_turner \
    --time-limit 900 \
    --output-dir benchmark_results
  ```

  Principais opções (veja `python3 benchmark_metrics.py --help` para a lista completa):

  - `--instances`: uma ou mais instâncias (ex.: `SP1 MP1 P5`);
  - `--formulations`: quais formulações rodar (`padrao`, `giortzis_turner`);
  - `--time-limit`: limite de tempo (segundos) para as formulações de PLI;
  - `--output-dir`: pasta onde salvar os CSVs de saída.

- **Geração dos gráficos (`plot_benchmark_results.py`)**: lê `summary.csv` e os
  `history_*.csv` gerados por `benchmark_metrics.py` e produz os gráficos em `figures/`
  (convergência de limitantes, tamanho do modelo, gap no limite de tempo, escalabilidade,
  tempo de execução, melhores limitantes por instância e comparação com os spans
  publicados por Aardal et al., quando houver dados o suficiente para cada um). Também não é interativo.

  ```bash
  python3 plot_benchmark_results.py --results-dir benchmark_results --figures-dir figures
  ```

  Principais opções:

  - `--results-dir`: pasta com `summary.csv`/`history_*.csv` (a mesma passada como
    `--output-dir` para `benchmark_metrics.py`);
  - `--figures-dir`: pasta onde salvar os `.png` gerados.
