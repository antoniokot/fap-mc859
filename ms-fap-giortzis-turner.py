from pyscipopt import Model
from instances import AVAILABLE_INSTANCES, load_instance
from distance_matrix import get_distance_matrix
from heuristics import heuristic_initial_solution, apply_warm_start
from solution_utils import get_used_frequencies

# Formulação de Giortzis & Turner (sem f_max/z_max explícitos)
def trivial_lower_bound(demand, delta_matrix):
  # Não é uma bound ótima, apenas uma bound trivial baseada na separação mínima entre frequências de uma mesma célula.
  # O cálculo é feito considerando que cada célula v precisa de demand[v] frequências separadas por pelo menos delta(v,v).
  num_cells = len(demand)
  return 1 + max((demand[v] - 1) * delta_matrix[v, v] for v in range(num_cells))


def build_ms_fap_giortzis_turner(demand, delta_matrix, f_max):
  # Formulação de Giortzis & Turner, com z_min fixado em
  # 1, o que elimina totalmente as variáveis l_f e as  restrições (29)/(31) do artigo.

  num_cells = len(demand)
  lb = max(1, trivial_lower_bound(demand, delta_matrix))

  model = Model("MS_FAP_Giortzis_Turner")

  # 1. Variáveis Binárias x[v, f]
  x = {}
  for v in range(num_cells):
    for f in range(1, f_max + 1):
      x[v, f] = model.addVar(vtype="B", name=f"x_{v}_{f}")

  # 2. Variáveis Binárias u[f]: f é a maior frequência usada
  u = {}
  for f in range(lb, f_max + 1):
    u[f] = model.addVar(vtype="B", name=f"u_{f}")

  # 3. Restrição de Demanda Múltipla m(v)
  for v in range(num_cells):
    model.addCons(
      sum(x[v, f] for f in range(1, f_max + 1)) == demand[v],
      name=f"m({v+1})"
    )

  # 4. Restrições de Separação Espectral (Co-celular e Inter-celular)
  for cu in range(num_cells):
    for cv in range(cu, num_cells):
      d_uv = delta_matrix[cu, cv]
      if d_uv > 0:
        for f in range(1, f_max + 1):
          g_lo = max(1, f - d_uv + 1)
          g_hi = min(f_max, f + d_uv - 1)
          for g in range(g_lo, g_hi + 1):
            if cu == cv and f >= g:
              continue
            model.addCons(
              x[cu, f] + x[cv, g] <= 1,
              name=f"dist_{cu+1}_{cv+1}_f{f}_g{g}"
            )

  # 5. Exatamente uma frequência marcada como a maior usada (eq. 28)
  model.addCons(sum(u[f] for f in u) == 1, name="unique_max")

  # 6. Nenhuma célula pode usar frequência maior que a marcada como máxima (eq. 30).
  # Agregada por (v, f): x[v,f] + sum(u[g] para todo g < f) <= 1
  for v in range(num_cells):
    for f in range(1, f_max + 1):
      smaller_u = [u[g] for g in u if g < f]
      if smaller_u:
        model.addCons(x[v, f] + sum(smaller_u) <= 1, name=f"ub_link_{v}_{f}")

  # z_min fixado em 1 -> sem variáveis l_f nem restrições (29)/(31)

  model.setObjective(sum(f * u[f] for f in u) - 1, "minimize")

  return model, x, u


if __name__ == "__main__":
  print("==============================================")
  print(" SOLVER MS-FAP - FORMULAÇÃO GIORTZIS & TURNER ")
  print("==============================================")

  print(f"Disponível: {', '.join(AVAILABLE_INSTANCES)}")

  instance_name = input("\nEscolha a instância: ")
  max_time = input("Limite de tempo (em segundos): ")

  demand, reuse_distances, axial_coords = load_instance(instance_name)

  delta_matrix = get_distance_matrix(len(demand), reuse_distances, axial_coords)
  print(f"Instância Selecionada: {instance_name}")
  print(f"Total de frequências a alocar: {sum(demand)} canais")

  print("\nRodando heurística construtiva para obter upper bound / solução inicial...")

  assignment, heuristic_span = heuristic_initial_solution(demand, delta_matrix)
  lb_trivial = trivial_lower_bound(demand, delta_matrix)

  print(f"  Upper bound da heurística (span): {heuristic_span}")
  print(f"  Lower bound trivial (co-canal dentro da própria célula): {lb_trivial}")

  f_max = heuristic_span
  print(f"\nConstruindo o modelo PLI (Giortzis & Turner) no SCIP (f_max = {f_max}, "
        f"domínio de u_f restrito a [{lb_trivial}, {f_max}])...")
  model, x, u = build_ms_fap_giortzis_turner(demand, delta_matrix, f_max=f_max)

  print("Aplicando solução inicial (warm start) da heurística...")
  accepted = apply_warm_start(model, x, u, assignment, heuristic_span)
  print(f"  Solução inicial aceita pelo SCIP: {accepted}")

  if max_time.strip() and int(max_time) > 0:
    model.setParam("limits/time", max_time)

  print("Iniciando a otimização no SCIP...\n")
  try:
    model.optimize()
  except KeyboardInterrupt:
    print("\n[Interrompido pelo usuário - relatando a melhor solução encontrada até agora.]")

  status = model.getStatus()
  print(f"\nStatus Final da Solução: {status.upper()}")

  if model.getNSols() > 0:
    objective = model.getObjVal()
    dual_bound = model.getDualbound()
    primal_bound = model.getPrimalbound()
    max_freq = int(objective) + 1  # objective = zmax - zmin = zmax - 1
    gap = model.getGap() * 100

    if status == "optimal":
      print("(Solução comprovadamente ÓTIMA - gap fechado em 0%.)")
    else:
      print(f"(Solução ainda NÃO comprovada ótima - gap atual de {gap:.2f}%)")

    print(f"Dual bound encontrado (dual bound): {dual_bound}")
    print(f"Primal bound encontrado (primal bound): {primal_bound}")
    print(f"Span (zmax - zmin): {int(objective)}")
    print(f"Maior frequência usada: {max_freq}")
    print(f"Primal bound da heurística, para comparação: {heuristic_span}")

    used_freq = get_used_frequencies(model, len(demand), x, f_max)
    print("Frequências Utilizadas:")
    for i in range(1, len(demand) + 1):
      print(f"  Célula {i}: {used_freq[i]}")
  else:
    print("Nenhuma solução viável encontrada até o momento (nem pela heurística, que "
          "deveria ter servido de solução inicial.")
