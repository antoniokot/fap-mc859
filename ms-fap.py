from pyscipopt import Model
from instances import AVAILABLE_INSTANCES, load_instance
from distance_matrix import get_distance_matrix
from solution_utils import get_used_frequencies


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


if __name__ == "__main__":
  print("==============================================")
  print(" SOLVER MS-FAP - BENCHMARK FILADÉLFIA ")
  print("==============================================")

  # Define a instância a ser utilizada no teste
  print(f"Disponível: {', '.join(AVAILABLE_INSTANCES)}")

  instance_name = input("\nEscolha a instância: ")
  max_time = input("Limite de tempo (em segundos): ")
  f_max_est = int(input("Estimativa inicial de span: "))

  demand, reuse_distances, axial_coords = load_instance(instance_name)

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
    dual_bound = model.getDualbound()
    primal_bound = model.getPrimalbound()
    print(f"Dual bound encontrado (dual bound): {dual_bound}")
    print(f"Primal bound encontrado (primal bound): {primal_bound}")
    print(f"Menor Span Encontrado (z_max): {int(best_span)}")
    print("Frequências Utilizadas:")

    for i in range(1, len(demand) + 1):
      print(f"  Célula {i}: {used_freq[i]}")
