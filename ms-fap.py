import numpy as np
try:
    from pyscipopt import Model
    HAS_SCIP = True
except ImportError:
    HAS_SCIP = False

DEMANDS = {
  "P1": [8, 25, 8, 8, 8, 15, 18, 52, 77, 28, 13, 15, 31, 15, 36, 57, 28, 8, 10, 13, 8],
  "P2": [8, 25, 8, 8, 8, 15, 18, 52, 77, 28, 13, 15, 31, 15, 36, 57, 28, 8, 10, 13, 8],
  "P3": [5, 5, 5, 8, 12, 25, 30, 25, 30, 40, 40, 45, 20, 30, 25, 15, 15, 30, 20, 20, 25],
  "P4": [5, 5, 5, 8, 12, 25, 30, 25, 30, 40, 40, 45, 20, 30, 25, 15, 15, 30, 20, 20, 25],
  "P5": [20] * 21,
  "P6": [20] * 21,
  "P7": [16, 50, 16, 16, 16, 30, 36, 104, 154, 56, 26, 30, 62, 30, 72, 114, 56, 16, 20, 26, 16],
  "P8": [8, 25, 8, 8, 8, 15, 18, 52, 77, 28, 13, 15, 31, 15, 36, 57, 28, 8, 10, 13, 8],
  "P9": [32, 100, 32, 32, 32, 60, 72, 208, 308, 112, 52, 60, 124, 60, 144, 228, 112, 32, 40, 52, 32],
}

REUSE_DISTANCES = {
  "P1": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "P2": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
  "P3": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "P4": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
  "P5": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "P6": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
  "P7": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "P8": [2 * np.sqrt(3), 2, 1, 1, 1, 0],
  "P9": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
}

# Definição das coordenadas axiais (q,r) das células da grade hexagonal proposta pelo modelo "Philadelphia Minimum Span Instances"
# A ordem de definição de cada célula corresponde ao desenho do layout hexagonal da rede.
AXIAL_COORDS = {
  # Linha 1 (5 células: 1, 2, 3, 4, 5)
  1: (0, 0), 2: (1, 0), 3: (2, 0), 4: (3, 0), 5: (4, 0),
  # Linha 2 (7 células: 6, 7, 8, 9, 10, 11, 12)
  6: (-2, 1), 7: (-1, 1), 8: (0, 1), 9: (1, 1), 10: (2, 1), 11: (3, 1), 12: (4, 1),
  # Linha 3 (6 células: 13, 14, 15, 16, 17, 18)
  13: (-3, 2), 14: (-2, 2), 15: (-1, 2), 16: (0, 2), 17: (1, 2), 18: (2, 2),
  # Linha 4 (3 células: 19, 20, 21)
  19: (-1, 3), 20: (0, 3), 21: (1, 3)
}

def get_distance_matrix(reuse_distances):
  num_cells = 21
  delta = np.zeros((num_cells, num_cells), dtype=int)
  fix = 1e-5

  for i in range(1, num_cells + 1):
    for j in range(1, num_cells + 1):
      if i == j:  # Restrição Co-celular na mesma torre: |f_v - f_w| >= 5
        delta[i - 1, j - 1] = 5
      else:
        q1, r1 = AXIAL_COORDS[i]
        q2, r2 = AXIAL_COORDS[j]
        dq, dr = q1 - q2, r1 - r2

        # Distância euclidiana entre células hexagonais em coordenadas axiais
        dist = np.sqrt(3) * np.sqrt(dq**2 + dr**2 + dq * dr)

        if dist < reuse_distances[0] + fix:  # 1º Anel de Vizinhos (Canais Adjacentes): |f_v - f_w| >= 2
          delta[i - 1, j - 1] = 2
        elif dist < reuse_distances[1] - fix:  # 2º e 3º Anéis (Co-canal): |f_v - f_w| >= 1
          delta[i - 1, j - 1] = 1
        else:  # Reuso Livre: dist >= d_0
          delta[i - 1, j - 1] = 0

  return delta

def build_ms_fap_scip(demand, delta_matrix, f_max=1000):
  num_cells = len(demand)
  model = Model("MS_FAP_Philadelphia")

  # 1. Variável de Decisão: Maior frequência utilizada (z_max)
  z_max = model.addVar(vtype="I", name="z_max", lb=1, ub=f_max)

  # 2. Variáveis Binárias x[v, f]
  x = {}
  for v in range(num_cells):
    for f in range(1, f_max + 1):
      x[v, f] = model.addVar(vtype="B", name=f"x_{v}_{f}")

  # 3. Variáveis Binárias y[f] representando se a frequência f está sendo utilizada
  y = {}
  for f in range(1, f_max + 1):
    y[f] = model.addVar(vtype="B", name=f"y_{f}")

  # 4. Restrição de Demanda Múltipla m(v)
  for v in range(num_cells):
    model.addCons(
      sum(x[v, f] for f in range(1, f_max + 1)) == demand[v],
      name=f"m({v+1})"
    )

  # 5. Restrição de Definição do z_max
  for v in range(num_cells):
    for f in range(1, f_max + 1):
      model.addCons(z_max >= f * y[f], name=f"z_max_biggest_{f}")

  # 6. Restrição de Atribuição sse y[f] = 1 se a frequência f está sendo utilizada
  for v in range(num_cells):
    for f in range(1, f_max + 1):
      model.addCons(x[v, f] <= y[f], name=f"assign_{v}_{f}")

  # 7. Restrições de Separação Espectral (Co-celular e Inter-celular)
  for u in range(num_cells):
    for v in range(u, num_cells):
      d_uv = delta_matrix[u, v]
      if d_uv > 0:
        for f in range(1, f_max + 1):
          for g in range(1, f_max + 1):
            if u == v and f >= g:
              continue
            if abs(f - g) < d_uv:
              model.addCons(
                x[u, f] + x[v, g] <= 1,
                name=f"dist_{u+1}_{v+1}_f{f}_g{g}"
              )

  # Função Objetivo: minimizar o Span
  model.setObjective(z_max, "minimize")

  return model, z_max

if __name__ == "__main__":
  print("* SOLVER MS-FAP - BENCHMARK FILADÉLFIA *")

  # Define a instância a ser utilizada no teste \
  # Por padrão, escolhe-se a instância P5 por ser mais homogênea em termos de demanda
  instance_name = "P5"
  demand = DEMANDS[instance_name]
  reuse_distances = REUSE_DISTANCES[instance_name]

  # Gerar matriz de separação com base nas distâncias de reuso
  delta_matrix = get_distance_matrix(reuse_distances)
  print(f"Instância Selecionada: {instance_name}")
  print(f"Total de frequências a alocar: {sum(demand)} canais")
  print(f"Dimensão da Matriz de Separação: {delta_matrix.shape}")

  # Estimativa inicial do limite superior do span para P5 (sabemos que o ótimo conhecido é 239)
  f_max_est = 260
  print(f"\nConstruindo o modelo PLI no SCIP (f_max = {f_max_est})...")
  model, z_max = build_ms_fap_scip(demand, delta_matrix, f_max=f_max_est)

  print("Iniciando a otimização no SCIP...\n")
  model.optimize()
  status = model.getStatus()
  print(f"\nStatus Final da Solução: {status.upper()}")

  if status == "optimal":
    best_span = model.getVal(z_max)
    print(f"Menor Span Encontrado (z_max): {int(best_span)}")
    print(f"Frequências Utilizadas: {[f for f in range(1, f_max_est + 1) if model.getVal(f'y_{f}') > 0]}")
