import argparse
import csv
import importlib.util
import os
import signal
import time

from instances import load_instance
from distance_matrix import get_distance_matrix
from heuristics import heuristic_initial_solution, apply_warm_start


def _load_hyphenated_module(path, name):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

bruteforce = _load_hyphenated_module(os.path.join(_THIS_DIR, "brute-force-ms-fap.py"), "ms_fap_bruteforce")

_ms_fap_standard = None
_ms_fap_gt = None


def _get_ms_fap_standard():
  global _ms_fap_standard
  if _ms_fap_standard is None:
    _ms_fap_standard = _load_hyphenated_module(os.path.join(_THIS_DIR, "ms-fap.py"), "ms_fap_standard")
  return _ms_fap_standard


def _get_ms_fap_gt():
  global _ms_fap_gt
  if _ms_fap_gt is None:
    _ms_fap_gt = _load_hyphenated_module(os.path.join(_THIS_DIR, "ms-fap-giortzis-turner.py"), "ms_fap_giortzis_turner")
  return _ms_fap_gt


def _make_bound_tracker_class():
  from pyscipopt import Eventhdlr, SCIP_EVENTTYPE

  class BoundTracker(Eventhdlr):

    def __init__(self, node_sample_every=50):
      super().__init__()
      self.history = []
      self.node_sample_every = node_sample_every
      self._last_sampled_node = -1

    def eventinit(self):
      self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
      self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)

    def eventexit(self):
      try:
        self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED, self)
      except Exception:
        pass

    def _record(self):
      m = self.model
      try:
        self.history.append({
          "time": m.getSolvingTime(),
          "node": m.getNNodes(),
          "dualbound": m.getDualbound(),
          "primalbound": m.getPrimalbound(),
          "gap": m.getGap(),
        })
      except Exception:
        pass

    def eventexec(self, event):
      try:
        etype = event.getType()
      except Exception:
        return
      if etype == SCIP_EVENTTYPE.BESTSOLFOUND:
        self._record()
        return
      try:
        node = self.model.getNNodes()
      except Exception:
        return
      if node - self._last_sampled_node >= self.node_sample_every:
        self._last_sampled_node = node
        self._record()

  return BoundTracker


def _maxfreq_offset(formulation):
  return 1 if formulation == "giortzis_turner" else 0


def run_ilp(formulation, instance_name, time_limit, output_dir, node_sample_every=50):
  demand, reuse_distances, axial_coords = load_instance(instance_name)
  num_cells = len(demand)
  delta_matrix = get_distance_matrix(num_cells, reuse_distances, axial_coords)

  print(f"[{formulation}] {instance_name}: rodando heurística construtiva (upper bound / warm start)...")
  assignment, heuristic_span = heuristic_initial_solution(demand, delta_matrix)
  ms_fap_gt = _get_ms_fap_gt()  # trivial_lower_bound não depende da formulação escolhida
  trivial_lb = ms_fap_gt.trivial_lower_bound(demand, delta_matrix)
  f_max = heuristic_span

  BoundTracker = _make_bound_tracker_class()
  tracker = BoundTracker(node_sample_every=node_sample_every)

  build_start = time.time()
  u = None
  if formulation == "padrao":
    ms_fap_standard = _get_ms_fap_standard()
    model, z_max, x = ms_fap_standard.build_ms_fap_scip(demand, delta_matrix, f_max=f_max)
  elif formulation == "giortzis_turner":
    model, x, u = ms_fap_gt.build_ms_fap_giortzis_turner(demand, delta_matrix, f_max=f_max)
  else:
    raise ValueError(f"Formulação ILP desconhecida: {formulation}")
  build_time = time.time() - build_start

  n_vars_original = n_conss_original = None
  try:
    n_vars_original = model.getNVars()
    n_conss_original = model.getNConss()
  except Exception as e:
    print(f"  Aviso: não foi possível ler o tamanho original do modelo ({e}).")

  try:
    model.includeEventhdlr(tracker, "BoundTracker", "Rastreia dual/primal bound ao longo do tempo")
  except Exception as e:
    print(f"  Aviso: não foi possível registrar o rastreador de bounds ({e}); "
          f"history_{formulation}_{instance_name}.csv ficará vazio.")

  warm_start_accepted = None
  if formulation == "giortzis_turner":
    try:
      warm_start_accepted = apply_warm_start(model, x, u, assignment, heuristic_span)
    except Exception as e:
      print(f"  Aviso: warm start falhou ({e}).")
      warm_start_accepted = False

  if time_limit and time_limit > 0:
    model.setParam("limits/time", time_limit)

  print(f"[{formulation}] {instance_name}: otimizando (limite de tempo = {time_limit}s)...")
  try:
    model.optimize()
  except KeyboardInterrupt:
    print("  [Interrompido pelo usuário - registrando o que já foi encontrado até agora.]")

  status = None
  try:
    status = model.getStatus()
  except Exception as e:
    print(f"  Aviso: não foi possível ler o status final ({e}).")

  offset = _maxfreq_offset(formulation)
  has_solution = False
  try:
    has_solution = model.getNSols() > 0
  except Exception:
    pass

  row = {
    "formulation": formulation,
    "instance": instance_name,
    "num_cells": num_cells,
    "status": status,
    "heuristic_span": heuristic_span,
    "trivial_lb": trivial_lb,
    "n_vars_original": n_vars_original,
    "n_conss_original": n_conss_original,
    "warm_start_accepted": warm_start_accepted,
    "build_time_s": build_time,
  }

  simple_getters = {
    "n_nodes": "getNNodes",
    "solving_time_s": "getSolvingTime",
    "n_vars_final": "getNVars",
    "n_conss_final": "getNConss",
  }
  for key, method_name in simple_getters.items():
    try:
      row[key] = getattr(model, method_name)()
    except Exception as e:
      print(f"  Aviso: não foi possível coletar '{key}' ({e}).")
      row[key] = None

  solution_fields = {
    "raw_dual_bound": "getDualbound",
    "raw_primal_bound": "getPrimalbound",
    "gap_pct": None,  # tratado à parte, é getGap()*100
  }
  if has_solution:
    try:
      row["raw_dual_bound"] = model.getDualbound()
    except Exception as e:
      print(f"  Aviso: não foi possível coletar dual bound ({e}).")
      row["raw_dual_bound"] = None
    try:
      row["raw_primal_bound"] = model.getPrimalbound()
    except Exception as e:
      print(f"  Aviso: não foi possível coletar primal bound ({e}).")
      row["raw_primal_bound"] = None
    try:
      row["gap_pct"] = model.getGap() * 100
    except Exception as e:
      print(f"  Aviso: não foi possível coletar o gap ({e}).")
      row["gap_pct"] = None
  else:
    row["raw_dual_bound"] = row["raw_primal_bound"] = row["gap_pct"] = None

  row["dual_bound_maxfreq"] = (row["raw_dual_bound"] + offset) if row["raw_dual_bound"] is not None else None
  row["primal_bound_maxfreq"] = (row["raw_primal_bound"] + offset) if row["raw_primal_bound"] is not None else None
  row["max_frequency"] = row["primal_bound_maxfreq"]  # melhor solução encontrada, em frequência real

  history_path = os.path.join(output_dir, f"history_{formulation}_{instance_name}.csv")
  with open(history_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["time", "node", "dualbound_maxfreq", "primalbound_maxfreq", "gap"])
    writer.writeheader()
    for entry in tracker.history:
      writer.writerow({
        "time": entry["time"],
        "node": entry["node"],
        "dualbound_maxfreq": entry["dualbound"] + offset,
        "primalbound_maxfreq": entry["primalbound"] + offset,
        "gap": entry["gap"],
      })

  return row


class _BruteForceTimeout(Exception):
  pass


def _raise_bruteforce_timeout(signum, frame):
  raise _BruteForceTimeout()


def run_bruteforce(instance_name, output_dir, time_limit=None):
  demand, reuse_distances, axial_coords = load_instance(instance_name)
  num_cells = len(demand)
  delta_matrix = get_distance_matrix(num_cells, reuse_distances, axial_coords)

  # Upper bound da heurística como teto de busca (sempre um span viável, então a força
  # bruta nunca deveria precisar testar além disso -- ver heuristics.py).
  _, heuristic_span = heuristic_initial_solution(demand, delta_matrix)

  has_alarm = hasattr(signal, "SIGALRM")
  if time_limit and not has_alarm:
    print("  Aviso: signal.SIGALRM indisponível nesta plataforma -- rodando SEM limite de "
          "tempo (o --bruteforce-time-limit pedido será ignorado).")

  print(f"[forca_bruta] {instance_name}: rodando "
        f"({'limite de ' + str(time_limit) + 's' if (time_limit and has_alarm) else 'sem limite de tempo embutido'}; "
        f"Ctrl+C também interrompe e registra o progresso parcial)...")
  start = time.time()
  span = None
  timed_out = False
  previous_handler = None
  try:
    if time_limit and has_alarm:
      previous_handler = signal.signal(signal.SIGALRM, _raise_bruteforce_timeout)
      signal.alarm(int(time_limit))
    span, _ = bruteforce.find_minimum_span(demand, delta_matrix, span_upper=heuristic_span, verbose=False)
  except _BruteForceTimeout:
    timed_out = True
    print(f"  [Limite de {time_limit}s atingido -- interrompido, sem solução encontrada até aqui.]")
  except KeyboardInterrupt:
    print("  [Interrompido pelo usuário.]")
  finally:
    if time_limit and has_alarm:
      signal.alarm(0)
      if previous_handler is not None:
        signal.signal(signal.SIGALRM, previous_handler)
  elapsed = time.time() - start

  if span is not None:
    status = "completed"
  elif timed_out:
    status = f"timeout_apos_{time_limit}s_sem_solucao"
  else:
    status = "interrupted_or_not_found_within_heuristic_ub"

  return {
    "formulation": "forca_bruta",
    "instance": instance_name,
    "num_cells": num_cells,
    "status": status,
    "heuristic_span": heuristic_span,
    "max_frequency": span,
    "solving_time_s": elapsed,
  }


ALL_SUMMARY_FIELDS = [
  "formulation", "instance", "num_cells", "status", "max_frequency",
  "dual_bound_maxfreq", "primal_bound_maxfreq", "gap_pct", "n_nodes",
  "solving_time_s", "build_time_s", "n_vars_original", "n_conss_original",
  "n_vars_final", "n_conss_final", "heuristic_span", "trivial_lb",
  "warm_start_accepted", "raw_dual_bound", "raw_primal_bound",
]


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--instances", nargs="+", required=True, help="Nomes das instâncias (ex.: SP1 MP1 P5)")
  parser.add_argument(
    "--formulations", nargs="+", default=["padrao", "giortzis_turner"],
    choices=["padrao", "giortzis_turner", "forca_bruta"],
    help="Quais formulações rodar para cada instância (padrão: as duas ILP, sem força bruta)",
  )
  parser.add_argument("--time-limit", type=float, default=300, help="Limite de tempo em segundos para as formulações ILP (padrao/giortzis_turner)")
  parser.add_argument("--output-dir", default="benchmark_results", help="Pasta onde salvar summary.csv e history_*.csv")
  parser.add_argument("--node-sample-every", type=int, default=50, help="Amostra o dual/primal bound a cada N nós do branch-and-bound, além de toda nova solução incumbente")
  parser.add_argument(
    "--bruteforce-time-limit", type=float, default=None,
    help="Limite de tempo em segundos só para a formulação forca_bruta (ela não tem um "
         "limite embutido -- ver docstring de run_bruteforce). Sem isso, roda até terminar "
         "ou até Ctrl+C.",
  )
  args = parser.parse_args()

  os.makedirs(args.output_dir, exist_ok=True)
  summary_path = os.path.join(args.output_dir, "summary.csv")
  needs_header = not (os.path.exists(summary_path) and os.path.getsize(summary_path) > 0)

  with open(summary_path, "a", newline="") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=ALL_SUMMARY_FIELDS, extrasaction="ignore")
    if needs_header:
      writer.writeheader()
      summary_file.flush()  # garante o cabeçalho no disco mesmo se a 1ª instância travar

    for instance_name in args.instances:
      for formulation in args.formulations:
        print(f"\n=== {formulation} / {instance_name} ===")
        try:
          if formulation == "forca_bruta":
            row = run_bruteforce(instance_name, args.output_dir, time_limit=args.bruteforce_time_limit)
          else:
            row = run_ilp(formulation, instance_name, args.time_limit, args.output_dir, args.node_sample_every)
        except Exception as e:
          print(f"  ERRO ao rodar {formulation}/{instance_name}: {e}")
          row = {"formulation": formulation, "instance": instance_name, "status": f"erro: {e}"}
        writer.writerow(row)
        summary_file.flush()

  print(f"\nResultados agregados em: {summary_path}")
  print(f"Séries de convergência (uma por formulação ILP/instância) em: {args.output_dir}/history_*.csv")


if __name__ == "__main__":
  main()
