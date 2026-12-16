#!/usr/bin/env python3
"""
Dataset DISC-B (espectrogramas micro-Doppler) para el VQ-VAE.

Sirve para SINGLE (split_discb.csv, de tensorizar_disc_b.py) y para MULTIPLE
(split_discbm.csv, de tensorizar_disc_b_multiple.py): se elige con csv_nombre.
En MULTIPLE (ancho 61) las filas 31-33 son relleno con ceros, así que el NMSE se mide
sin ellas (DISCB_FILAS_SIN_CENTRO, las mismas filas que el NMSE principal de SINGLE).

Lee los trozos que hizo tensorizar_disc_b.py:
  - cada .pt es un tensor (1, 64, 64) en float8_e4m3fn: 64 velocidades x 64 instantes;
  - las 64 filas son datos. Las filas 31-33 son la raya de velocidad cero (lo que no se
    mueve), que los autores no quitan en DISC-B. El modelo entrena con las 64 filas, y el
    NMSE se mide de dos formas: sin las filas 31-33 (DISCB_FILAS_SIN_CENTRO, la principal,
    comparable con DISC-A) y con las 64;
  - el reparto train/val/test está en split_discb.csv (por grabación), en la misma carpeta.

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

DISCB_CHANNELS = 1
DISCB_VELOCIDADES = 64          # filas (eje vertical)
DISCB_INSTANTES = 64            # columnas (eje horizontal), unos 0,57 s
DISCB_FILAS_CENTRALES = [31, 32, 33]   # raya de velocidad cero
DISCB_FILAS_SIN_CENTRO = [i for i in range(DISCB_VELOCIDADES) if i not in DISCB_FILAS_CENTRALES]
DISCB_FILAS_TODAS = list(range(DISCB_VELOCIDADES))
DISCB_SPLIT_CSV = "split_discb.csv"        # SINGLE
DISCBM_SPLIT_CSV = "split_discbm.csv"      # MULTIPLE (ancho 61)
SPLITS = ("train", "val", "test")


def leer_split_discb(root_dir, csv_nombre=DISCB_SPLIT_CSV):
    """Devuelve las filas del CSV del reparto como lista de diccionarios (en el orden del CSV)."""
    ruta = os.path.join(root_dir, csv_nombre)
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No encuentro {ruta}. Lanza antes el tensorizador.")
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def list_discb_files(root_dir, split=None, verbose=False, csv_nombre=DISCB_SPLIT_CSV):
    """
    Lista de ficheros .pt (rutas completas) de un split, en el orden del CSV
    (ordenados por grabación y trozo). split=None devuelve todos.
    Devuelve (ficheros, filas_del_csv).
    """
    filas = leer_split_discb(root_dir, csv_nombre)
    if split is not None:
        if split not in SPLITS:
            raise ValueError(f"split debe ser uno de {SPLITS} o None, no '{split}'")
        filas = [r for r in filas if r["split"] == split]
    ficheros = [os.path.join(root_dir, r["fichero"]) for r in filas]
    faltan = [f for f in ficheros if not os.path.isfile(f)]
    if faltan:
        raise FileNotFoundError(f"Faltan {len(faltan)} ficheros del CSV; el primero: {faltan[0]}")
    if verbose:
        print(f"--> DISC-B, {csv_nombre} ({split if split else 'todos'}): "
              f"{len(ficheros)} trozos en {root_dir}")
    return ficheros, filas


def load_discb(path, dtype=torch.float32):
    """Carga un .pt y lo pasa a dtype. Falla si no es un tensor."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"{os.path.basename(path)} no es un tensor: {type(obj).__name__}")
    return obj.to(dtype)


class DISCBTensorDataset(Dataset):
    """
    Trozos de DISC-B de un split ("train", "val", "test" o None para todos).
    Además de tensor_files guarda, para cada trozo, su actividad y su grabación
    (sirven luego para el NMSE por actividad y para la CNN).
    """

    def __init__(self, root_dir, split=None, data_type=torch.float32, csv_nombre=DISCB_SPLIT_CSV):
        self.root_dir = root_dir
        self.split = split
        self.data_type = data_type
        self.tensor_files, filas = list_discb_files(root_dir, split, verbose=True,
                                                    csv_nombre=csv_nombre)
        self.actividades = [r["actividad"] for r in filas]
        self.grabaciones = [r["grabacion"] for r in filas]

    def __len__(self):
        return len(self.tensor_files)

    def __getitem__(self, idx):
        f = self.tensor_files[idx]
        x = load_discb(f, self.data_type)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        esperado = (DISCB_CHANNELS, DISCB_VELOCIDADES, DISCB_INSTANTES)
        if tuple(x.shape) != esperado:
            raise ValueError(f"{os.path.basename(f)}: se esperaba {esperado}, llegó {tuple(x.shape)}")
        nombre = os.path.splitext(os.path.basename(f))[0]
        return x, nombre


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba de DISCBTensorDataset")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--csv", type=str, default=DISCB_SPLIT_CSV,
                        help=f"{DISCB_SPLIT_CSV} (SINGLE) o {DISCBM_SPLIT_CSV} (MULTIPLE)")
    args = parser.parse_args()
    root = os.path.expanduser(args.dataset_path)

    grabaciones = {}
    for s in SPLITS:
        _, filas = list_discb_files(root, s, csv_nombre=args.csv)
        grabaciones[s] = {r["grabacion"] for r in filas}
        print(f"    {s}: {len(filas)} trozos, {len(grabaciones[s])} grabaciones, "
              f"por actividad {dict(sorted(Counter(r['actividad'] for r in filas).items()))}")

    cruzadas = (grabaciones["train"] & grabaciones["val"]) | (grabaciones["train"] & grabaciones["test"]) \
        | (grabaciones["val"] & grabaciones["test"])
    assert not cruzadas, f"Hay grabaciones en más de un split: {sorted(cruzadas)[:5]}"
    print("[OK] Ninguna grabación está en dos splits.")

    ds = DISCBTensorDataset(root, split=None, csv_nombre=args.csv)
    raw = torch.load(ds.tensor_files[0], weights_only=False)
    print(f"Fichero en disco: forma {tuple(raw.shape)}, dtype {raw.dtype}")
    x, nombre = ds[random.randrange(len(ds))]
    print(f"Muestra: {tuple(x.shape)}, {x.dtype}, nombre: {nombre}")
    print(f"  rango: [{x.min():.3f}, {x.max():.3f}] | media filas 31-33: "
          f"{x[0, DISCB_FILAS_CENTRALES].mean():.3f} | resto: {x[0, DISCB_FILAS_SIN_CENTRO].mean():.3f}")
    assert x.shape == (DISCB_CHANNELS, DISCB_VELOCIDADES, DISCB_INSTANTES)
    print("[OK] Forma (1, 64, 64) correcta.")