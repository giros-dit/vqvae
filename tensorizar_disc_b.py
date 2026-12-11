#!/usr/bin/env python3
"""
Tensoriza los espectrogramas micro-Doppler de DISC-B (solo SINGLE, ancho 64) para el VQ-VAE / VQGAN.

Para cada grabación TEST<n>_<rep>_US_F<d>.npy (forma (T, 64), valores en [0, 1]):
  1. Toma la actividad del Excel (columna EXPERIMENT), cruzando por EXPERIMENT_FNAME.
  2. Quita las filas con NaN, si las hubiera.
  3. Transpone a (velocidades, tiempo). No hay relleno: las 64 velocidades son datos,
     incluida la raya de velocidad cero (los autores no restan lo estático en DISC-B).
  4. Corta en trozos de LARGO instantes sin solapar (se descarta el último incompleto).
  5. Guarda cada trozo como tensor (1, 64, LARGO) en float8_e4m3fn: <grabación>_c<trozo>.pt

Reparto 80/10/10 por grabación, estratificado por actividad, con semilla fija, en split_discb.csv.

Uso (desde giros29):
  python tensorizar_disc_b.py \
      --root ~/disco6g-data/datasets/DISC/disc_b/DISC_B \
      --out  ~/disco6g-data/datasets/DISC/disc_b/tensored/torch.float8_e4m3fn
"""

import argparse
import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_VEL = 64
CENTRALES = [31, 32, 33]                      # raya de velocidad cero (solo para informar)
SIN_CENTRO = [i for i in range(N_VEL) if i not in CENTRALES]
PATRON = re.compile(r"^TEST(\d+)_(\d+)_US_F(\d)\.npy$")
ACTIVIDADES = ["HANDS", "RUNNING", "SITTING", "STANDING", "WALKING"]
SPLITS = ["train", "val", "test"]


def nmse_db(x, q):
    return 10 * np.log10(((x - q) ** 2).sum() / (x ** 2).sum())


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
    p.add_argument("--root", required=True, help="Carpeta DISC_B (con micro_doppler_itft y el Excel)")
    p.add_argument("--out", required=True, help="Carpeta de salida (torch.float8_e4m3fn)")
    p.add_argument("--largo", type=int, default=64, help="Instantes por trozo")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--dt", type=float, default=8.9e-3,
                   help="Tiempo entre columnas en segundos (solo para el eje de la figura)")
    p.add_argument("--pdf", default="comprobacion_discb.pdf", help="Figura de comprobación")
    p.add_argument("--sobrescribir", action="store_true",
                   help="Permite escribir en una carpeta que ya tiene .pt")
    args = p.parse_args()

    root = Path(os.path.expanduser(args.root))
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")) and not args.sobrescribir:
        raise SystemExit(f"{out} ya tiene ficheros .pt. Usa --sobrescribir si quieres rehacerlos.")

    # ---------- 1. Excel: actividad y datos de cada grabación ----------
    x = pd.read_excel(root / "experiments_discb.xlsx")
    x["fichero"] = x["EXPERIMENT_FNAME"].astype(str).str.strip().str.replace(".mat", ".npy", regex=False)
    info = {r.fichero: r for r in x.itertuples(index=False)}

    # ---------- 2. Leer, limpiar y cortar ----------
    grabaciones, descartadas, ignoradas = {}, [], []
    nan_quitadas = 0
    for f in sorted((root / "micro_doppler_itft").glob("*.npy")):
        m = PATRON.match(f.name)
        if not m:                                   # MULTIPLE (con sufijo de persona) u otros
            ignoradas.append(f.name)
            continue
        datos = np.load(f)
        if datos.ndim != 2 or datos.shape[1] != N_VEL:
            ignoradas.append(f.name)
            continue
        r = info.get(f.name)
        if r is None or str(r.TARGET).strip() != "SINGLE":
            ignoradas.append(f.name)
            continue
        act = str(r.EXPERIMENT).strip().replace("_US", "")
        if act not in ACTIVIDADES:
            raise ValueError(f"{f.name}: actividad desconocida '{r.EXPERIMENT}'")

        largo_original = datos.shape[0]
        malas = np.isnan(datos).any(axis=1)
        nan_quitadas += int(malas.sum())
        datos = datos[~malas]
        n_trozos = datos.shape[0] // args.largo
        nombre = f.stem
        if n_trozos == 0:
            descartadas.append((nombre, datos.shape[0]))
            continue
        grabaciones[nombre] = dict(
            act=act, test=int(m.group(1)), rep=int(m.group(2)), equipo=f"F{m.group(3)}",
            sujeto=getattr(r, "_8", None), sala=str(r.ROOM).strip(), dia=str(r.DAY).strip(),
            mat=datos.T.astype(np.float32),                      # (64, T)
            largo_original=largo_original, n_trozos=n_trozos)

    print(f"Grabaciones SINGLE de ancho 64: {len(grabaciones)} "
          f"(ignorados {len(ignoradas)} ficheros MULTIPLE o de otro ancho)")
    print(f"Filas con NaN quitadas: {nan_quitadas}")
    print(f"Grabaciones descartadas por tener menos de {args.largo} instantes: "
          f"{len(descartadas)} {descartadas}")

    # ---------- 3. Reparto por grabación, estratificado por actividad ----------
    por_act = defaultdict(list)
    for nombre, g in grabaciones.items():
        por_act[g["act"]].append(nombre)
    split = repartir(por_act, args.semilla)

    # ---------- 4. Guardar los trozos y el CSV ----------
    filas_csv = []
    trozos_split, grabs_split = defaultdict(Counter), defaultdict(Counter)
    orig_todos, f8_todos = [], []
    train_vals = []
    ejemplos = {}
    for nombre in sorted(grabaciones):
        g = grabaciones[nombre]
        s = split[nombre]
        grabs_split[s][g["act"]] += 1
        for c in range(g["n_trozos"]):
            ini = c * args.largo
            trozo = g["mat"][:, ini:ini + args.largo]                # (64, largo)
            t = torch.from_numpy(np.ascontiguousarray(trozo)).unsqueeze(0).to(torch.float8_e4m3fn)
            fichero = f"{nombre}_c{c:03d}.pt"
            torch.save(t, out / fichero)
            q = t.to(torch.float32).numpy()[0]
            filas_csv.append(dict(
                fichero=fichero, grabacion=nombre, actividad=g["act"], test=g["test"],
                repeticion=g["rep"], sala=g["sala"], equipo=g["equipo"], dia=g["dia"],
                trozo=c, col_inicio=ini, largo_original=g["largo_original"],
                largo_usado=g["n_trozos"] * args.largo, split=s))
            trozos_split[s][g["act"]] += 1
            orig_todos.append(trozo.astype(np.float64))
            f8_todos.append(q.astype(np.float64))
            if s == "train":
                train_vals.append(q.astype(np.float64))
            if s == "test" and g["act"] not in ejemplos:
                ejemplos[g["act"]] = (fichero, q)

    ruta_csv = out / "split_discb.csv"
    with open(ruta_csv, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(filas_csv[0].keys()))
        w.writeheader()
        w.writerows(filas_csv)

    # ---------- 5. Resumen ----------
    print(f"\nTrozos guardados: {len(filas_csv)} en {out}")
    print(f"CSV del reparto: {ruta_csv}")
    for titulo, tabla in [("Grabaciones", grabs_split), ("Trozos", trozos_split)]:
        print(f"\n{titulo} por split y actividad:")
        print(f"{'':8s}" + "".join(f"{a:>10s}" for a in ACTIVIDADES) + f"{'total':>9s}")
        for s in SPLITS:
            fila = [tabla[s][a] for a in ACTIVIDADES]
            print(f"{s:8s}" + "".join(f"{n:>10d}" for n in fila) + f"{sum(fila):>9d}")

    total = sum(g["mat"].shape[1] for g in grabaciones.values())
    usado = sum(g["n_trozos"] * args.largo for g in grabaciones.values())
    print(f"\nInstantes usados: {usado} de {total} ({100 * usado / total:.1f} %)")

    O = np.concatenate(orig_todos, axis=1)
    Q = np.concatenate(f8_todos, axis=1)
    print(f"NMSE que introduce el float8: {nmse_db(O, Q):.1f} dB (64 filas) | "
          f"{nmse_db(O[SIN_CENTRO], Q[SIN_CENTRO]):.1f} dB (sin las filas 31-33)")
    TR = np.concatenate(train_vals, axis=1)
    print(f"Varianza del train (valores en float8): {TR.var():.6f} (64 filas) | "
          f"{TR[SIN_CENTRO].var():.6f} (sin las filas 31-33)")
    print(f"Media de las filas 31-33 en el train: {TR[CENTRALES].mean():.3f} "
          f"(resto: {TR[SIN_CENTRO].mean():.3f})")

    # ---------- 6. Figura de comprobación ----------
    dv = (3e8 / 60e9) / (2 * 64 * (args.dt / 32))
    fig, axes = plt.subplots(1, len(ejemplos), figsize=(3.0 * len(ejemplos), 3.6),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (act, (fichero, m)) in zip(axes, sorted(ejemplos.items())):
        im = ax.imshow(m, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                       extent=[0, args.largo * args.dt, -32.5 * dv, 31.5 * dv],
                       interpolation="nearest")
        ax.set_title(f"{act}\n{fichero}", fontsize=8)
        ax.set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Velocidad (m/s)")
    fig.colorbar(im, ax=axes, shrink=0.9, label="Valor normalizado")
    fig.savefig(args.pdf, bbox_inches="tight")
    print(f"Figura de comprobación: {args.pdf}")


if __name__ == "__main__":
    main()