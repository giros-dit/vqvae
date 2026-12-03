#!/usr/bin/env python3
"""
Dataset DISC-A (espectrogramas micro-Doppler) para el VQ-VAE.

Lee los trozos que hizo tensorizar_disc_a.py:
  - cada .pt es un tensor (1, 64, 64) en float8_e4m3fn: 64 velocidades x 64 instantes;
  - las filas 30-34 son relleno (ceros), las otras 59 son datos reales;
  - el reparto train/val/test está en split_disca.csv (por grabación), en la misma carpeta.

Devuelve (tensor float32 (1, 64, 64), nombre_del_fichero_sin_.pt), igual que los demás datasets.
No hace padding: 64 x 64 ya se divide entre 2 y entre 4 en los dos ejes.
"""

import argparse
import csv
import os
import random
from collections import Counter

import torch
from torch.utils.data import Dataset

DISCA_CHANNELS = 1
DISCA_VELOCIDADES = 64          # filas (eje vertical)
DISCA_INSTANTES = 64            # columnas (eje horizontal), 0,55 s
DISCA_FILAS_RELLENO = list(range(30, 35))
DISCA_FILAS_REALES = [i for i in range(DISCA_VELOCIDADES) if i not in DISCA_FILAS_RELLENO]
DISCA_SPLIT_CSV = "split_disca.csv"
SPLITS = ("train", "val", "test")


def leer_split_disca(root_dir):
    """Devuelve las filas de split_disca.csv como lista de diccionarios (en el orden del CSV)."""
    ruta = os.path.join(root_dir, DISCA_SPLIT_CSV)
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No encuentro {ruta}. Lanza antes tensorizar_disc_a.py.")
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def list_disca_files(root_dir, split=None, verbose=False):
    """
    Lista de ficheros .pt (rutas completas) de un split, en el orden del CSV
    (ordenados por grabación y trozo). split=None devuelve todos.
    Devuelve (ficheros, filas_del_csv).
    """
    filas = leer_split_disca(root_dir)
    if split is not None:
        if split not in SPLITS:
            raise ValueError(f"split debe ser uno de {SPLITS} o None, no '{split}'")
        filas = [r for r in filas if r["split"] == split]
    ficheros = [os.path.join(root_dir, r["fichero"]) for r in filas]
    faltan = [f for f in ficheros if not os.path.isfile(f)]
    if faltan:
        raise FileNotFoundError(f"Faltan {len(faltan)} ficheros del CSV; el primero: {faltan[0]}")
    if verbose:
        print(f"--> DISC-A ({split if split else 'todos'}): {len(ficheros)} trozos en {root_dir}")
    return ficheros, filas


def load_disca(path, dtype=torch.float32):
    """Carga un .pt y lo pasa a dtype. Falla si no es un tensor."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"{os.path.basename(path)} no es un tensor: {type(obj).__name__}")
    return obj.to(dtype)


class DISCATensorDataset(Dataset):
    """
    Trozos de DISC-A de un split ("train", "val", "test" o None para todos).
    Además de tensor_files guarda, para cada trozo, su actividad y su grabación
    (sirven luego para el NMSE por actividad y para la CNN).
    """

    def __init__(self, root_dir, split=None, data_type=torch.float32):
        self.root_dir = root_dir
        self.split = split
        self.data_type = data_type
        self.tensor_files, filas = list_disca_files(root_dir, split, verbose=True)
        self.actividades = [r["actividad"] for r in filas]
        self.grabaciones = [r["grabacion"] for r in filas]

    def __len__(self):
        return len(self.tensor_files)

    def __getitem__(self, idx):
        f = self.tensor_files[idx]
        x = load_disca(f, self.data_type)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        esperado = (DISCA_CHANNELS, DISCA_VELOCIDADES, DISCA_INSTANTES)
        if tuple(x.shape) != esperado:
            raise ValueError(f"{os.path.basename(f)}: se esperaba {esperado}, llegó {tuple(x.shape)}")
        nombre = os.path.splitext(os.path.basename(f))[0]
        return x, nombre


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba de DISCATensorDataset")
    parser.add_argument("--dataset_path", type=str, required=True)
    args = parser.parse_args()
    root = os.path.expanduser(args.dataset_path)

    grabaciones = {}
    for s in SPLITS:
        ds = DISCATensorDataset(root, split=s)
        grabaciones[s] = set(ds.grabaciones)
        print(f"    {s}: {len(ds)} trozos, {len(grabaciones[s])} grabaciones, "
              f"por actividad {dict(sorted(Counter(ds.actividades).items()))}")

    cruzadas = (grabaciones["train"] & grabaciones["val"]) | (grabaciones["train"] & grabaciones["test"]) \
        | (grabaciones["val"] & grabaciones["test"])
    assert not cruzadas, f"Hay grabaciones en más de un split: {sorted(cruzadas)[:5]}"
    print("[OK] Ninguna grabación está en dos splits.")

    ds = DISCATensorDataset(root, split="train")
    raw = torch.load(ds.tensor_files[0], weights_only=False)
    print(f"Fichero en disco: forma {tuple(raw.shape)}, dtype {raw.dtype}")
    x, nombre = ds[random.randrange(len(ds))]
    print(f"Muestra: {tuple(x.shape)}, {x.dtype}, nombre: {nombre}")
    print(f"  rango filas reales: [{x[0, DISCA_FILAS_REALES].min():.3f}, {x[0, DISCA_FILAS_REALES].max():.3f}]")
    assert x.shape == (DISCA_CHANNELS, DISCA_VELOCIDADES, DISCA_INSTANTES)
    assert torch.all(x[0, DISCA_FILAS_RELLENO] == 0), "Las filas 30-34 deberían ser cero"
    print("[OK] Forma (1, 64, 64) correcta y filas 30-34 a cero.")