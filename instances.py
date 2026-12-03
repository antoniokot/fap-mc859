import numpy as np

# Instâncias do Filadélfia
# https://fap.zib.de/problems/Philadelphia/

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

# Cálculo de cada uma das coordenadas

# Direita: (q+1, r)
# Esquerda: (q-1, r)
# Superior-Esquerda: (q, r-1)
# Superior-Direita: (q+1, r-1)
# Inferior-Esquerda: (q-1, r+1)
# Inferior-Direita: (q, r+1)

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

MEDIUM_DEMANDS = {
  "MP1": [5] * 14,
  "MP2": [3] * 14,
}

MEDIUM_REUSE_DISTANCES = {
  "MP1": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "MP2": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
}

MEDIUM_AXIAL_COORDS = {k: v for k, v in AXIAL_COORDS.items() if k <= 14}

# Instâncias pequenas para testes rápidos
SMALL_DEMANDS = {
  "SP1": [5] * 7,
  "SP2": [3] * 7,
  "SP3": [2] * 7,
  "SP4": [4] * 7,
}

SMALL_REUSE_DISTANCES = {
  "SP1": [2 * np.sqrt(3), np.sqrt(3), 1, 1, 1, 0],
  "SP2": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
  "SP3": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
  "SP4": [np.sqrt(7), np.sqrt(3), 1, 1, 1, 0],
}

SMALL_AXIAL_COORDS = {
  1: (0, 0), 2: (1, 0),
  3: (-1, 1), 4: (0, 1), 5: (1, 1),
  6: (-1, 2), 7: (0, 2)
}

AVAILABLE_INSTANCES = list(DEMANDS.keys()) + list(MEDIUM_DEMANDS.keys()) + list(SMALL_DEMANDS.keys())


def load_instance(instance_name):
  if instance_name in DEMANDS:
    return DEMANDS[instance_name], REUSE_DISTANCES[instance_name], AXIAL_COORDS
  if instance_name in MEDIUM_DEMANDS:
    return MEDIUM_DEMANDS[instance_name], MEDIUM_REUSE_DISTANCES[instance_name], MEDIUM_AXIAL_COORDS
  if instance_name in SMALL_DEMANDS:
    return SMALL_DEMANDS[instance_name], SMALL_REUSE_DISTANCES[instance_name], SMALL_AXIAL_COORDS
  raise ValueError(f"Instância desconhecida: {instance_name}")
