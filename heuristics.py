def vertex_degree(v, demand, delta_matrix, num_cells):
  # Definição do "peso" do vértice v: soma das demandas das células vizinhas ponderadas pela
  # separação exigida, subtraindo a separação co-celular da própria célula.

  return sum(demand[u] * delta_matrix[u, v] for u in range(num_cells)) - delta_matrix[v, v]


# Heurística gulosa para o MS-FAP: fornece upper bound de span + uma solução inicial viável.
def heuristic_initial_solution(demand, delta_matrix):
  num_cells = len(demand)

  # Vizinhos de v com separação exigida > 0 (inclui a própria célula, por causa de delta(v,v)).
  # Lista de lista de vizinhos com a separação exigida (gap) para cada célula.
  neighbors = []
  for v in range(num_cells):
    v_neighbors = []
    for u in range(num_cells):
      gap = delta_matrix[v, u]
      if gap > 0:
        v_neighbors.append((u, int(gap)))
    neighbors.append(v_neighbors)

  # Ordena as células por grau decrescente (highest degree first), seguindo Sivarajan et al. [119]
  # testada pelos próprios autores nas instâncias Filadélfia.
  order = sorted(
    range(num_cells),
    key=lambda v: vertex_degree(v, demand, delta_matrix, num_cells),
    reverse=True,
  )

  freqs_used = [[] for _ in range(num_cells)]
  assignment = [[] for _ in range(num_cells)]
  span = 1

  #  Atribui frequências por "atribuição canônica" (Aardal et al., Seção 3.3, eqs. 37-38):
  #  f_1 = 1
  #  f_k = min{f >= 1 : |f - f_r| >= delta(v_r, v_k), r = 1, ..., k-1}

  for v in order:
    for _ in range(demand[v]):
      f = 1
      changed = True
      while changed:
        changed = False
        for u, gap in neighbors[v]:
          for g in freqs_used[u]:
            # Se a frequência candidata f está dentro do intervalo proibido imposto pela frequência g da célula vizinha u,
            # ajusta f para o primeiro valor permitido.
            if abs(f - g) < gap and g + gap > f:
              f = g + gap
              changed = True

      freqs_used[v].append(f)
      assignment[v].append(f)
      span = max(span, f)

  # Retorna a atribuição de frequências por célula e o span máximo encontrado.
  return assignment, span


def apply_warm_start(model, x, u, assignment, span):
  try:
    model.presolve()
  except Exception as e:
    print(f"  Aviso: não foi possível pré-resolver o modelo antes do warm start ({e}).")
    return False

  try:
    sol = model.createSol()
  except Exception as e:
    print(f"  Aviso: não foi possível aplicar o warm start ({e}). Seguindo sem ele.")
    return False

  skipped = 0
  for v, freqs in enumerate(assignment):
    for f in freqs:
      try:
        model.setSolVal(sol, x[v, f], 1)
      except Exception:
        skipped += 1

  if span in u:
    try:
      model.setSolVal(sol, u[span], 1)
    except Exception:
      skipped += 1

  if skipped:
    print(f"  Aviso: {skipped} valor(es) da solução inicial não puderam ser aplicados.")

  try:
    return bool(model.trySol(sol))
  except Exception as e:
    print(f"  Aviso: não foi possível aplicar o warm start ({e}); seguindo sem ele.")
    return False
