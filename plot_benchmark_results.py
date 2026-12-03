import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Tabela 2, Aardal et al. (2001) -- ver seção "Bibliografia / Referências" do CLAUDE.md.
PUBLISHED_OPTIMA = {
  "P1": 426, "P2": 426, "P3": 257, "P4": 252, "P5": 239,
  "P6": 177, "P7": 855, "P8": 524, "P9": 1713,
}

FORMULATION_LABELS = {
  "padrao": r"Padrão ($z_{max}$, eq. 19)",
  "giortzis_turner": r"Giortzis & Turner ($u_f$)",
  "forca_bruta": "Força bruta",
}

FORMULATION_COLORS = {
  "padrao": "tab:blue",
  "giortzis_turner": "tab:orange",
  "forca_bruta": "tab:green",
}


def _label(formulation):
  return FORMULATION_LABELS.get(formulation, formulation)


def _color(formulation):
  return FORMULATION_COLORS.get(formulation, "tab:gray")


def load_summary(results_dir):
  path = os.path.join(results_dir, "summary.csv")
  return pd.read_csv(path)


def load_history(results_dir, formulation, instance):
  path = os.path.join(results_dir, f"history_{formulation}_{instance}.csv")
  if not os.path.exists(path):
    return None
  df = pd.read_csv(path)
  return df if not df.empty else None


def _ordered_instances(df):
  sizes = df.dropna(subset=["num_cells"]).drop_duplicates("instance").set_index("instance")["num_cells"]
  return sorted(sizes.index, key=lambda name: (sizes[name], name))


# Valor sentinela que o SCIP reporta para dual/primal bound antes da primeira solução
# incumbente (±1e20, ver getDualbound()/getPrimalbound()). Não é um limitante de verdade --
# plotá-lo faz o eixo Y inteiro ser dominado por esse valor, achatando o restante da curva
# em uma linha reta perto de zero. Cada série (dual/primal) é filtrada separadamente, pois
# uma pode já ter um valor válido enquanto a outra ainda está no sentinela (ex.: dual bound
# já encontrado no nó raiz, mas nenhuma solução viável ainda).
_BOUND_SENTINEL = 1e19


def plot_convergence(results_dir, figures_dir, instances, df):
  # Além do sentinela acima, o SCIP às vezes reporta, logo nos primeiros nós, um dual bound
  # genuíno (não ±1e20) mas ainda muito frouxo -- ex.: -444 para a instância SP1, antes da
  # relaxação linear da raiz estar de fato resolvida. Esse valor não é um bug nem um
  # sentinela, mas também não é informativo: o limitante inferior trivial (trivial_lb,
  # calculado sem o SCIP a partir da demanda e da separação co-celular) já é uma garantia
  # válida mais forte. Por isso, qualquer dual bound reportado abaixo do limitante trivial é
  # descartado do gráfico -- ele nunca é mais informativo do que o trivial, só mais antigo.
  trivial_lb_by_instance = (
    df.dropna(subset=["trivial_lb"]).drop_duplicates("instance").set_index("instance")["trivial_lb"]
  )

  # Maior frequência comprovadamente ótima para a instância (menor max_frequency entre as
  # execuções com status == "optimal"). Só existe uma linha de referência de "ótimo" quando
  # alguma formulação de fato provou a otimalidade -- caso contrário, não há valor para
  # afirmar como ótimo, e a linha de referência é simplesmente omitida.
  optimal_by_instance = (
    df[df["status"] == "optimal"].dropna(subset=["max_frequency"])
      .groupby("instance")["max_frequency"].min()
  )

  for instance in instances:
    lb_floor = trivial_lb_by_instance.get(instance)
    optimal = optimal_by_instance.get(instance)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted_any = False
    for formulation in ["padrao", "giortzis_turner"]:
      hist = load_history(results_dir, formulation, instance)
      if hist is None:
        continue
      plotted_any = True
      color = _color(formulation)
      dual = hist[hist["dualbound_maxfreq"].abs() < _BOUND_SENTINEL]
      if lb_floor is not None:
        above_floor = dual[dual["dualbound_maxfreq"] >= lb_floor]
        # Só aplica o corte se ainda sobrarem >= 2 pontos -- com só 1 ponto (ou 0), a linha
        # fica invisível, e é melhor mostrar o valor frouxo do que não mostrar nada (casos
        # de histórico muito esparso, ex.: instâncias resolvidas em poucos nós).
        if len(above_floor) >= 2:
          dual = above_floor
      primal = hist[hist["primalbound_maxfreq"].abs() < _BOUND_SENTINEL]
      ax.step(dual["time"], dual["dualbound_maxfreq"], where="post", color=color,
              linestyle="--", label=f"{_label(formulation)} – limitante inferior")
      ax.step(primal["time"], primal["primalbound_maxfreq"], where="post", color=color,
              linestyle="-", label=f"{_label(formulation)} – limitante superior")
    if not plotted_any:
      plt.close(fig)
      continue

    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Maior frequência usada")
    ax.set_title(f"Convergência dos limitantes – {instance}")
    ax.grid(alpha=0.3)

    # Linhas de referência (ótimo comprovado e limitante trivial), com o valor escrito à
    # direita -- o mesmo recurso usado nas Figuras 2/3 do relatório final.
    x_right = ax.get_xlim()[1]
    if optimal is not None:
      ax.axhline(optimal, color="gray", lw=0.8, ls=":")
      ax.text(x_right, optimal, f" ótimo = {optimal:.0f}", color="gray", fontsize=8,
              ha="right", va="bottom")
    if lb_floor is not None:
      ax.axhline(lb_floor, color="gray", lw=0.8, ls=":")
      ax.text(x_right, lb_floor, f" LB trivial = {lb_floor:.0f}", color="gray", fontsize=8,
              ha="right", va="bottom")

    ax.margins(y=0.1)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path = os.path.join(figures_dir, f"convergence_{instance}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {out_path}")


def plot_model_size(df, figures_dir):
  ilp_df = df[df["formulation"].isin(["padrao", "giortzis_turner"])].dropna(subset=["n_vars_original"])
  if ilp_df.empty:
    print("  Sem dados de tamanho de modelo (n_vars_original) -- pulando model_size.png.")
    return
  order = [i for i in _ordered_instances(df) if i in ilp_df["instance"].values]
  fig, axes = plt.subplots(1, 2, figsize=(12, 5))
  for ax, col, title in zip(
    axes, ["n_vars_original", "n_conss_original"], ["Variáveis (modelo original)", "Restrições (modelo original)"]
  ):
    pivot = ilp_df.pivot_table(index="instance", columns="formulation", values=col, aggfunc="first").reindex(order)
    pivot.plot(kind="bar", ax=ax, color=[_color(c) for c in pivot.columns])
    ax.set_title(title)
    ax.set_ylabel("Quantidade")
    ax.set_xlabel("Instância")
    ax.legend([_label(c) for c in pivot.columns])
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "model_size.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")


def plot_gap_at_timeout(df, figures_dir):
  ilp_df = df[df["formulation"].isin(["padrao", "giortzis_turner"])].dropna(subset=["gap_pct"]).copy()
  if ilp_df.empty:
    print("  Sem dados de gap (gap_pct) -- pulando gap_at_timeout.png.")
    return
  order = [i for i in _ordered_instances(df) if i in ilp_df["instance"].values]

  ilp_df["occurrence"] = ilp_df.groupby(["instance", "formulation"]).cumcount() + 1
  occurrences = sorted(ilp_df["occurrence"].unique())

  fig, axes = plt.subplots(1, len(occurrences), figsize=(6.5 * len(occurrences), 5), sharey=True, squeeze=False)
  axes = axes[0]
  for ax, occurrence in zip(axes, occurrences):
    occ_df = ilp_df[ilp_df["occurrence"] == occurrence]
    pivot = occ_df.pivot_table(index="instance", columns="formulation", values="gap_pct", aggfunc="first").reindex(order)
    pivot.plot(kind="bar", ax=ax, color=[_color(c) for c in pivot.columns])
    ax.set_ylabel("Gap de otimalidade (%)")
    ax.set_xlabel("Instância")
    ax.legend([_label(c) if c in FORMULATION_LABELS else c for c in pivot.columns], fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    for container in ax.containers:
      ax.bar_label(container, fmt="%.1f", fontsize=7, padding=2)
    ax.margins(y=0.15)

    timelimit_rows = occ_df[occ_df["status"] == "timelimit"]
    if not timelimit_rows.empty:
      time_limit = timelimit_rows["solving_time_s"].max()
      ax.set_title(f"Execução {occurrence} -- limite de tempo ≈ {time_limit:.0f}s")
    else:
      ax.set_title(f"Execução {occurrence} (todas convergiram antes do limite)")

  fig.suptitle("Gap no limite de tempo, por formulação")
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "gap_at_timeout.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")


def plot_scalability(df, figures_dir):
  fig, ax = plt.subplots(figsize=(8, 5))
  plotted_any = False
  for formulation in df["formulation"].dropna().unique():
    sub = df[df["formulation"] == formulation].dropna(subset=["solving_time_s", "num_cells"]).sort_values("num_cells")
    if sub.empty:
      continue
    plotted_any = True
    ax.plot(sub["num_cells"], sub["solving_time_s"], "o-", color=_color(formulation), label=_label(formulation))
  if not plotted_any:
    plt.close(fig)
    print("  Sem dados de tempo de resolução (solving_time_s) -- pulando scalability.png.")
    return
  ax.set_yscale("log")
  ax.set_xlabel("Número de células")
  ax.set_ylabel("Tempo de resolução (s, escala log)")
  ax.set_title("Escalabilidade por tamanho de instância")
  ax.legend()
  ax.grid(alpha=0.3, which="both")
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "scalability.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")


def _is_timeout(formulation, status):
  status = "" if pd.isna(status) else str(status)
  if formulation == "forca_bruta":
    return status.startswith("timeout")
  return status == "timelimit"


def _format_duration(seconds):
  if seconds < 60:
    return f"{seconds:.1f}s"
  minutes = seconds / 60
  if minutes < 60:
    return f"{minutes:.1f}min"
  return f"{minutes / 60:.1f}h"


def plot_execution_time(df, figures_dir):
  sub = df.dropna(subset=["solving_time_s", "instance", "formulation"]).copy()
  if sub.empty:
    print("  Sem dados de tempo de execução (solving_time_s) -- pulando execution_time.png.")
    return

  sub = sub.sort_values("solving_time_s").drop_duplicates(subset=["instance", "formulation"], keep="last")
  sub["timed_out"] = sub.apply(lambda r: _is_timeout(r["formulation"], r.get("status")), axis=1)

  order = [i for i in _ordered_instances(df) if i in sub["instance"].values]
  formulations = [f for f in ["padrao", "giortzis_turner", "forca_bruta"] if f in sub["formulation"].unique()]
  if not order or not formulations:
    print("  Sem dados suficientes -- pulando execution_time.png.")
    return

  fig, ax = plt.subplots(figsize=(9, 5.5))
  n_bars = len(formulations)
  bar_width = 0.8 / n_bars
  x = list(range(len(order)))

  any_timeout = False
  timeout_details = []
  for i, formulation in enumerate(formulations):
    positions, heights, labels_s, timeouts = [], [], [], []
    for xi, inst in zip(x, order):
      row = sub[(sub["instance"] == inst) & (sub["formulation"] == formulation)]
      if row.empty:
        continue
      r = row.iloc[0]
      seconds = float(r["solving_time_s"])
      positions.append(xi + (i - (n_bars - 1) / 2) * bar_width)
      heights.append(seconds)  # eixo em segundos, escala log (ver motivo abaixo)
      labels_s.append(_format_duration(seconds))
      timeouts.append(bool(r["timed_out"]))
      if r["timed_out"]:
        timeout_details.append(f"{formulation}/{inst} ({_format_duration(seconds)})")
    if not heights:
      continue
    bars = ax.bar(positions, heights, width=bar_width * 0.95, color=_color(formulation), label=_label(formulation))
    for bar, height, label_s, timeout in zip(bars, heights, labels_s, timeouts):
      any_timeout = any_timeout or timeout
      if timeout:
        bar.set_hatch("///")
        bar.set_edgecolor("black")
      text = f"{label_s} (timeout)" if timeout else label_s
      ax.annotate(text, xy=(bar.get_x() + bar.get_width() / 2, height),
                  xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                  fontsize=7, rotation=90)

  ax.set_yscale("log")
  ymin, ymax = ax.get_ylim()
  ax.set_ylim(ymin, ymax * 4)
  ax.set_xticks(x)
  ax.set_xticklabels(order)
  ax.set_xlabel("Instância")
  ax.set_ylabel("Tempo de execução (s, escala log)")
  ax.set_title("Tempo de execução por instância e formulação")

  handles, labels = ax.get_legend_handles_labels()
  if any_timeout:
    timeout_patch = plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="///")
    handles.append(timeout_patch)
    labels.append("Timeout (não convergiu dentro do limite de tempo)")
  ax.legend(handles, labels, fontsize=8)
  ax.grid(alpha=0.3, axis="y")
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "execution_time.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")
  if timeout_details:
    print(f"  Atenção -- timeout detectado em: {', '.join(timeout_details)}")


def plot_bounds(df, figures_dir):
  ilp_df = df[df["formulation"].isin(["padrao", "giortzis_turner"])].copy()
  lower_df = ilp_df.dropna(subset=["dual_bound_maxfreq"])
  upper_df = ilp_df.dropna(subset=["primal_bound_maxfreq"])
  if lower_df.empty and upper_df.empty:
    print("  Sem dados de bounds (dual_bound_maxfreq/primal_bound_maxfreq) -- pulando bounds.png.")
    return

  order = [i for i in _ordered_instances(df) if i in set(lower_df["instance"]) | set(upper_df["instance"])]

  lower_pivot = lower_df.pivot_table(
    index="instance", columns="formulation", values="dual_bound_maxfreq", aggfunc="max"
  ).reindex(order)
  upper_pivot = upper_df.pivot_table(
    index="instance", columns="formulation", values="primal_bound_maxfreq", aggfunc="min"
  ).reindex(order)

  trivial_lb = (df.dropna(subset=["trivial_lb"]).drop_duplicates("instance")
                .set_index("instance")["trivial_lb"].reindex(order))
  heuristic_ub = (df.dropna(subset=["heuristic_span"]).drop_duplicates("instance")
                  .set_index("instance")["heuristic_span"].reindex(order))
  if not trivial_lb.dropna().empty:
    lower_pivot["Trivial (baseline)"] = trivial_lb
  if not heuristic_ub.dropna().empty:
    upper_pivot["Heurística (baseline)"] = heuristic_ub

  fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
  for ax, pivot, title, ylabel in zip(
    axes,
    [lower_pivot, upper_pivot],
    ["Melhor lower bound encontrado", "Melhor upper bound encontrado"],
    ["Lower bound (maior frequência)", "Upper bound (maior frequência)"],
  ):
    if pivot.empty or pivot.dropna(how="all").empty:
      ax.set_visible(False)
      continue
    colors = [_color(c) if c in FORMULATION_COLORS else "tab:gray" for c in pivot.columns]
    pivot.plot(kind="bar", ax=ax, color=colors)
    ax.set_title(title)
    ax.set_xlabel("Instância")
    ax.set_ylabel(ylabel)
    ax.legend([_label(c) if c in FORMULATION_LABELS else c for c in pivot.columns], fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    for container in ax.containers:
      ax.bar_label(container, fmt="%.0f", fontsize=7, padding=2)
    ax.margins(y=0.12)

  fig.suptitle("Lower e upper bounds encontrados, por instância")
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "bounds.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")


def plot_vs_published(df, figures_dir):
  sub = df[df["instance"].isin(PUBLISHED_OPTIMA.keys())].dropna(subset=["max_frequency"])
  if sub.empty:
    print("  Sem instâncias P1-P9 com max_frequency preenchido -- pulando vs_published.png.")
    return
  pivot = sub.pivot_table(index="instance", columns="formulation", values="max_frequency", aggfunc="first")
  pivot["Publicado (Aardal et al.)"] = pd.Series(PUBLISHED_OPTIMA)
  order = [i for i in sorted(pivot.index, key=lambda n: int(n[1:])) if i in pivot.index]
  pivot = pivot.reindex(order)
  colors = [_color(c) if c in FORMULATION_COLORS else "tab:gray" for c in pivot.columns]
  fig, ax = plt.subplots(figsize=(9, 5))
  pivot.plot(kind="bar", ax=ax, color=colors)
  ax.set_ylabel("Maior frequência usada (span)")
  ax.set_xlabel("Instância")
  ax.set_title("Comparação com os spans publicados (Aardal et al.)")
  ax.legend([_label(c) if c in FORMULATION_LABELS else c for c in pivot.columns])
  fig.tight_layout()
  out_path = os.path.join(figures_dir, "vs_published.png")
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"  Salvo: {out_path}")


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--results-dir", default="benchmark_results")
  parser.add_argument("--figures-dir", default="figures")
  args = parser.parse_args()

  os.makedirs(args.figures_dir, exist_ok=True)
  df = load_summary(args.results_dir)
  instances = _ordered_instances(df)

  steps = [
    ("convergência de bounds", lambda: plot_convergence(args.results_dir, args.figures_dir, instances, df)),
    ("tamanho do modelo", lambda: plot_model_size(df, args.figures_dir)),
    ("gap no timeout", lambda: plot_gap_at_timeout(df, args.figures_dir)),
    ("escalabilidade", lambda: plot_scalability(df, args.figures_dir)),
    ("tempo de execução (com timeouts)", lambda: plot_execution_time(df, args.figures_dir)),
    ("lower/upper bounds por instância", lambda: plot_bounds(df, args.figures_dir)),
    ("comparação com a bibliografia", lambda: plot_vs_published(df, args.figures_dir)),
  ]
  for description, step in steps:
    print(f"Gerando gráfico de {description}...")
    try:
      step()
    except Exception as e:
      print(f"  Aviso: falhou ao gerar o gráfico de {description} ({e}); seguindo para o próximo.")

  print(f"\nGráficos (os que tinham dados suficientes) salvos em: {args.figures_dir}/")


if __name__ == "__main__":
  main()
