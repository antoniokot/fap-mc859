import itertools
import time
import numpy as np
from instances import SMALL_DEMANDS, SMALL_REUSE_DISTANCES, SMALL_AXIAL_COORDS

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


def respects_min_gap(combination, gap):
  for i in range(len(combination) - 1):
    current_f = combination[i]
    next_f = combination[i + 1]

    if next_f - current_f < gap:
      return False

  return True


def generate_cell_candidates(span, count, gap):
  candidates = []

  # Produz as combinações de frequências possíveis para a célula, respeitando o span e a demanda
  all_combinations = itertools.combinations(range(1, span + 1), count)

  for combination in all_combinations:
    if respects_min_gap(combination, gap):
      candidates.append(combination)

  return candidates


def is_compatible(v, candidate_freqs, freqs_per_cell, delta_matrix):
  # Verifica retroativamente se a combinação de frequências candidata para a célula v é compatível
  # com as células já atribuídas (u < v)
  for u in range(v):
    gap = delta_matrix[v, u]

    if gap == 0:
      continue

    # Pega frequência a frequência entre a lista candidata da célula v e as frequências já atribuídas à célula u,
    # verificando se respeitam o gap mínimo.
    for f in candidate_freqs:
      for g in freqs_per_cell[u]:
        if abs(f - g) < gap:
          return False
  return True


def solve_brute_force(demand, delta_matrix, span):
  num_cells = len(demand)
  candidates_per_cell = []

  for v in range(num_cells):
    if demand[v] == 0:
      candidates_per_cell.append([()])
      continue

    # Gera todas as combinações de frequências para a célula v que respeitam a separação mínima interna (co-celular)
    candidates = generate_cell_candidates(span, demand[v], delta_matrix[v, v])

    if not candidates:
      return None

    # Cada célula terá sua lista de combinações candidatas armazenada em candidates_per_cell
    candidates_per_cell.append(candidates)

  freqs_per_cell = [None] * num_cells

  if backtracking(0, num_cells, candidates_per_cell, freqs_per_cell, delta_matrix):
    return [list(freqs) for freqs in freqs_per_cell]

  return None

def backtracking(v, num_cells, candidates_per_cell, freqs_per_cell, delta_matrix):
  if v == num_cells:
    return True

  # Tenta atribuir uma combinação de frequências, das possíveis candidatas, à célula v que seja compatível com as células já atribuídas
  for candidate in candidates_per_cell[v]:
    # Se a combinação candidata for compatível com as células já atribuídas, tenta atribuí-la à célula v
    if is_compatible(v, candidate, freqs_per_cell, delta_matrix):
      freqs_per_cell[v] = candidate

      # Chama backtracking para a próxima célula, que pode retornar True se encontrar uma solução completa
      # ou False se não houver solução com essa atribuição.
      # E aí, se a chamada recursiva retornar False, o loop continua tentando outras combinações candidatas.
      if backtracking(v + 1, num_cells, candidates_per_cell, freqs_per_cell, delta_matrix):
        return True

    freqs_per_cell[v] = None

  return False

def find_minimum_span(demand, delta_matrix, span_upper=200, verbose=True):
  span = 0

  while span <= span_upper:
    if verbose:
      print(f"Testando span = {span}...")

    freqs_per_cell = solve_brute_force(demand, delta_matrix, span)

    if freqs_per_cell is not None:
      return span, freqs_per_cell

    span += 1

  return None, None


if __name__ == "__main__":
  print("* SOLVER MS-FAP - FORÇA BRUTA (INSTÂNCIAS PEQUENAS) *")

  small_instances = list(SMALL_DEMANDS.keys())
  print(f"Disponível: {', '.join(small_instances)}")

  instance_name = input("\nEscolha a instância pequena: ")

  if instance_name not in SMALL_DEMANDS:
    raise ValueError(f"Instância desconhecida ou não é uma instância pequena: {instance_name}")

  demand = SMALL_DEMANDS[instance_name]
  reuse_distances = SMALL_REUSE_DISTANCES[instance_name]
  axial_coords = SMALL_AXIAL_COORDS

  delta_matrix = get_distance_matrix(len(demand), reuse_distances, axial_coords)

  print(f"\nInstância Selecionada: {instance_name}")
  print(f"Demandas por célula: {demand}")
  print(f"Total de frequências a alocar: {sum(demand)} canais")
  print(f"Dimensão da Matriz de Separação: {delta_matrix.shape}")

  print("\nBuscando o menor span por força bruta (combinações exaustivas)...\n")
  start = time.time()
  best_span, assignment = find_minimum_span(demand, delta_matrix)
  elapsed = time.time() - start

  if best_span is None:
    print("\nNenhuma solução encontrada dentro do limite de span testado.")
  else:
    print(f"\nMenor Span Encontrado (força bruta): {best_span}")
    print(f"Tempo de execução: {elapsed:.2f}s")

    print("Frequências atribuídas por célula:")
    for c in range(len(demand)):
      print(f"  Célula {c + 1}: {list(assignment[c])}")
