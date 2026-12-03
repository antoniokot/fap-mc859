def get_used_frequencies(model, num_cells, x, f_max):
  used_freq = {}

  for i in range(num_cells):
    used_freq[i + 1] = [f for f in range(1, f_max + 1) if model.getVal(x[i, f]) > 0.5]

  return used_freq
