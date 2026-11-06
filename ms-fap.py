import numpy as np
from pyscipopt import Model
from instances import DEMANDS, REUSE_DISTANCES, AXIAL_COORDS, AVAILABLE_INSTANCES, SMALL_DEMANDS, SMALL_REUSE_DISTANCES, SMALL_AXIAL_COORDS

def get_distance_matrix(num_cells, reuse_distances, axial_coords):
  delta = np.zeros((num_cells, num_cells), dtype=int)

  # (d_0, d_1, d_2, d_3, d_4, d_5) = (2*sqrt{3}, sqrt{3}, 1, 1, 1, 0) e k = 5
  # T_{vw} = T^{j-1} sempre que d_j <= d_{vw} < d_{j-1}, j pertencente a {1, ..., k}
  # T{x} = {0, ..., x}
  # |f_v - f_w| >= |T{x}| = j
  d_0 = reuse_distances[0]
  d_1 = reuse_distances[1]
  d_2 = reuse_distances[2]

  for i in range(1, num_cells + 1):
    for j in range(1, num_cells + 1):
      if i == j:  # Restrição Co-celular na mesma torre: |f_v - f_w| >= 5
        delta[i - 1, j - 1] = 5
      else:
        q1, r1 = axial_coords[i]
        q2, r2 = axial_coords[j]
        dq, dr = q1 - q2, r1 - r2

        # Distância euclidiana entre células hexagonais em coordenadas axiais
        # Normalizadas pelo raio do hexágono
        dist = np.sqrt(3) * np.sqrt(dq**2 + dr**2 + dq * dr)

        if d_2 <= dist < d_1:  # 1º Anel de Vizinhos (Canais Adjacentes): |f_v - f_w| >= 2
          delta[i - 1, j - 1] = 2
        elif d_1 <= dist < d_0:  # 2º e 3º Anéis (Co-canal): |f_v - f_w| >= 1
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

  return model, z_max, x



def get_used_frequencies(model, num_cells, x, f_max):
  used_freq = {}

  for i in range(num_cells):
    used_freq[i + 1] = [f for f in range(1, f_max + 1) if model.getVal(x[i, f]) > 0.5]

  return used_freq



if __name__ == "__main__":
  print("* SOLVER MS-FAP - BENCHMARK FILADÉLFIA *")

  # Define a instância a ser utilizada no teste
  print(f"Disponível: {', '.join(AVAILABLE_INSTANCES)}")

  instance_name = input("\nEscolha a instância: ")
  max_time = input("Limite de tempo (em segundos): ")
  f_max_est = int(input("Estimativa inicial de span: "))

  demand = []
  reuse_distances = []
  axial_coords = {}

  if instance_name in DEMANDS:
    demand = DEMANDS[instance_name]
    reuse_distances = REUSE_DISTANCES[instance_name]
    axial_coords = AXIAL_COORDS
  elif instance_name in SMALL_DEMANDS:
    demand = SMALL_DEMANDS[instance_name]
    reuse_distances = SMALL_REUSE_DISTANCES[instance_name]
    axial_coords = SMALL_AXIAL_COORDS
  else:
    raise ValueError(f"Instância desconhecida: {instance_name}")

  # Gerar matriz de separação com base nas distâncias de reuso
  delta_matrix = get_distance_matrix(len(demand), reuse_distances, axial_coords)
  print(f"Instância Selecionada: {instance_name}")
  print(f"Total de frequências a alocar: {sum(demand)} canais")
  print(f"Dimensão da Matriz de Separação: {delta_matrix.shape}")
  print("Matriz de Separação (delta):")
  print(delta_matrix)

  print(f"\nConstruindo o modelo PLI no SCIP (f_max = {f_max_est})...")
  model, z_max, x = build_ms_fap_scip(demand, delta_matrix, f_max=f_max_est)

  if max_time.strip() and int(max_time) > 0:
    model.setParam("limits/time", max_time)

  print("Iniciando a otimização no SCIP...\n")
  model.optimize()
  status = model.getStatus()
  print(f"\nStatus Final da Solução: {status.upper()}")

  used_freq = get_used_frequencies(model, len(demand), x, f_max_est)

  if status in ["optimal", "timelimit"]:
    best_span = model.getVal(z_max)
    lower_bound = model.getLowerbound()
    upper_bound = model.getUpperbound()
    print(f"Lower bound encontrado (lb): {lower_bound}")
    print(f"Upper bound encontrado (ub): {upper_bound}")
    print(f"Menor Span Encontrado (z_max): {int(best_span)}")
    print("Frequências Utilizadas:")

    for i in range(1, len(demand) + 1):
      print(f"  Célula {i}: {used_freq[i]}")
