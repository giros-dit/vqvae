#!/usr/bin/env python3
"""
Tensoriza los espectrogramas micro-Doppler de DISC-A para el VQ-VAE / VQGAN.

Para cada grabación ACTIVIDAD_persona_rep.npy (forma (T, 59), valores en [0, 1]):
  1. Quita las filas con NaN (están al principio).
  2. Transpone a (velocidades, tiempo) y rellena 59 -> 64 velocidades poniendo a cero las
     casillas centrales que quitaron los autores (filas 30-34). La fila i es la velocidad
     (i - 32) * 0,145 m/s.
  3. Corta en trozos de LARGO instantes sin solapar (se descarta el último incompleto).
  4. Guarda cada trozo como tensor (1, 64, LARGO) en float8_e4m3fn: <grabación>_c<trozo>.pt

Reparto 80/10/10 por grabación (todos los trozos de una grabación van al mismo split),
estratificado por actividad, con semilla fija. Se guarda en split_disca.csv, junto a los .pt,
con una fila por trozo. Ese CSV es la referencia para el entrenamiento, el compressor y la CNN.

Uso (desde giros29, que puede crear carpetas en el disco):
  python tensorizar_disc_a.py \
      --root ~/disco6g-data/datasets/DISC/disc_a/DISC_A/micro_doppler_stft \
      --out  ~/disco6g-data/datasets/DISC/disc_a/tensored/torch.float8_e4m3fn
"""

import argparse
import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_VEL = 64                         # velocidades de la STFT
QUITADAS = list(range(30, 35))     # casillas centrales que no vienen en el dataset
REALES = [i for i in range(N_VEL) if i not in QUITADAS]   # las 59 filas con datos
T = 2.7e-4                         # tiempo entre paquetes [s]
DT = 32 * T                        # tiempo entre columnas del espectrograma [s] (8,64 ms)
DV = (3e8 / 60e9) / (2 * 64 * T)   # resolución en velocidad [m/s] (≈ 0,145)
PATRON = re.compile(r"^([A-Z]+)_(\d+)_(\d+)\.npy$")
ACTIVIDADES = ["HANDS", "RUNNING", "SITTING", "WALKING"]
SPLITS = ["train", "val", "test"]


def nmse_float8(x):
    """NMSE (dB) que introduce guardar x en float8, solo sobre las filas reales."""
    x = torch.as_tensor(x, dtype=torch.float32)
    q = x.to(torch.float8_e4m3fn).to(torch.float32)
    return 10 * np.log10(((x - q) ** 2).sum().item() / (x ** 2).sum().item())


def repartir(grabaciones_por_act, semilla):
    """80/10/10 por grabación dentro de cada actividad. Devuelve {grabación: split}."""
    rng = np.random.default_rng(semilla)
    split = {}
    for act in ACTIVIDADES:
        grabs = sorted(grabaciones_por_act.get(act, []))
        orden = rng.permutation(len(grabs))
        n = len(grabs)
        n_test = int(round(0.1 * n))
        n_val = int(round(0.1 * n))
        for k, idx in enumerate(orden):
            g = grabs[idx]
            split[g] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    return split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="Carpeta micro_doppler_stft de DISC-A")
    p.add_argument("--out", required=True, help="Carpeta de salida (torch.float8_e4m3fn)")
    p.add_argument("--largo", type=int, default=64, help="Instantes por trozo")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--pdf", default="comprobacion_disca.pdf", help="Figura de comprobación")
    p.add_argument("--sobrescribir", action="store_true",
                   help="Permite escribir en una carpeta que ya tiene .pt")
    args = p.parse_args()

    root = Path(os.path.expanduser(args.root))
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")) and not args.sobrescribir:
        raise SystemExit(f"{out} ya tiene ficheros .pt. Usa --sobrescribir si quieres rehacerlos.")

    ficheros = sorted(root.glob("*.npy"))
    print(f"Ficheros .npy encontrados: {len(ficheros)}")

    # ---------- 1. Leer, limpiar y cortar ----------
    grabaciones = {}             # nombre -> dict con la matriz (64, T') y sus datos
    descartadas = []
    nan_quitadas, nan_no_al_principio = 0, []
    for f in ficheros:
        m = PATRON.match(f.name)
        if not m:
            print(f"[AVISO] Nombre inesperado, se ignora: {f.name}")
            continue
        act, persona, rep = m.group(1), int(m.group(2)), int(m.group(3))
        x = np.load(f)                                    # (T, 59)
        if x.ndim != 2 or x.shape[1] != len(REALES):
            raise ValueError(f"{f.name}: forma inesperada {x.shape}")
        largo_original = x.shape[0]

        malas = np.isnan(x).any(axis=1)
        if malas.any():
            idx = np.flatnonzero(malas)
            if not np.array_equal(idx, np.arange(len(idx))):
                nan_no_al_principio.append(f.name)
            nan_quitadas += int(malas.sum())
            x = x[~malas]

        n_trozos = x.shape[0] // args.largo
        nombre = f.stem
        if n_trozos == 0:
            descartadas.append((nombre, x.shape[0]))
            continue

        full = np.zeros((N_VEL, x.shape[0]), dtype=np.float32)   # (64, T')
        full[REALES, :] = x.T.astype(np.float32)
        grabaciones[nombre] = dict(act=act, persona=persona, rep=rep, mat=full,
                                   largo_original=largo_original, largo_limpio=x.shape[0],
                                   n_trozos=n_trozos)

    print(f"Filas con NaN quitadas: {nan_quitadas}")
    if nan_no_al_principio:
        print(f"[AVISO] Ficheros con NaN que no están al principio: {nan_no_al_principio}")
    print(f"Grabaciones descartadas por tener menos de {args.largo} instantes: "
          f"{len(descartadas)} {descartadas}")

    # ---------- 2. Reparto por grabación, estratificado por actividad ----------
    por_act = defaultdict(list)
    for nombre, g in grabaciones.items():
        por_act[g["act"]].append(nombre)
    split = repartir(por_act, args.semilla)

    # ---------- 3. Guardar los trozos y el CSV ----------
    filas_csv = []
    trozos_split = defaultdict(Counter)        # trozos_split[split][actividad]
    grabs_split = defaultdict(Counter)
    errores_f8, suma_train, suma2_train, n_train = [], 0.0, 0.0, 0
    ejemplos = {}                              # (actividad) -> trozo de test para la figura

    for nombre in sorted(grabaciones):
        g = grabaciones[nombre]
        s = split[nombre]
        grabs_split[s][g["act"]] += 1
        for c in range(g["n_trozos"]):
            ini = c * args.largo
            trozo = g["mat"][:, ini:ini + args.largo]                    # (64, largo) float32
            t = torch.from_numpy(trozo).unsqueeze(0).to(torch.float8_e4m3fn)
            fichero = f"{nombre}_c{c:03d}.pt"
            torch.save(t, out / fichero)

            filas_csv.append(dict(
                fichero=fichero, grabacion=nombre, actividad=g["act"], persona=g["persona"],
                repeticion=g["rep"], trozo=c, col_inicio=ini,
                largo_original=g["largo_original"], largo_limpio=g["largo_limpio"],
                largo_usado=g["n_trozos"] * args.largo, split=s))
            trozos_split[s][g["act"]] += 1

            reales = trozo[REALES, :]
            errores_f8.append(reales)
            if s == "train":
                q = t.to(torch.float32).numpy()[0][REALES, :].astype(np.float64)
                suma_train += q.sum()
                suma2_train += (q ** 2).sum()
                n_train += q.size
            if s == "test" and g["act"] not in ejemplos:
                ejemplos[g["act"]] = (fichero, t.to(torch.float32).numpy()[0])

    ruta_csv = out / "split_disca.csv"
    with open(ruta_csv, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(filas_csv[0].keys()))
        w.writeheader()
        w.writerows(filas_csv)

    # ---------- 4. Resumen ----------
    print(f"\nTrozos guardados: {len(filas_csv)} en {out}")
    print(f"CSV del reparto: {ruta_csv}")
    for titulo, tabla in [("Grabaciones", grabs_split), ("Trozos", trozos_split)]:
        print(f"\n{titulo} por split y actividad:")
        print(f"{'':8s}" + "".join(f"{a:>9s}" for a in ACTIVIDADES) + f"{'total':>9s}")
        for s in SPLITS:
            fila = [tabla[s][a] for a in ACTIVIDADES]
            print(f"{s:8s}" + "".join(f"{n:>9d}" for n in fila) + f"{sum(fila):>9d}")

    total = sum(g["largo_limpio"] for g in grabaciones.values())
    usado = sum(g["n_trozos"] * args.largo for g in grabaciones.values())
    print(f"\nInstantes usados: {usado} de {total} ({100 * usado / total:.1f} %)")
    print(f"NMSE que introduce el float8 (59 filas reales): "
          f"{nmse_float8(np.concatenate(errores_f8, axis=1)):.1f} dB")
    media = suma_train / n_train
    print(f"Varianza del train (59 filas reales, valores en float8): "
          f"{suma2_train / n_train - media ** 2:.6f}")

    # ---------- 5. Figura de comprobación ----------
    v = (np.arange(N_VEL) - 32) * DV
    fig, axes = plt.subplots(1, len(ejemplos), figsize=(3.2 * len(ejemplos), 3.6),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (act, (fichero, m)) in zip(axes, sorted(ejemplos.items())):
        im = ax.imshow(m, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                       extent=[0, args.largo * DT, v[0] - DV / 2, v[-1] + DV / 2],
                       interpolation="nearest")
        ax.set_title(f"{act}\n{fichero}", fontsize=8)
        ax.set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Velocidad (m/s)")
    fig.colorbar(im, ax=axes, shrink=0.9, label="Valor normalizado")
    fig.savefig(args.pdf, bbox_inches="tight")
    print(f"Figura de comprobación: {args.pdf}")


if __name__ == "__main__":
    main()