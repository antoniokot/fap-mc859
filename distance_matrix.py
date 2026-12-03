import numpy as np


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

        if d_2 <= dist <= d_1:  # 1º Anel de Vizinhos (Canais Adjacentes): |f_v - f_w| >= 2
          delta[i - 1, j - 1] = 2
        elif d_1 < dist <= d_0:  # 2º e 3º Anéis (Co-canal): |f_v - f_w| >= 1
          delta[i - 1, j - 1] = 1
        else:  # Reuso Livre: dist >= d_0
          delta[i - 1, j - 1] = 0

  return delta
