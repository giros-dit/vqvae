#!/usr/bin/env python3
"""
Tensoriza los espectrogramas micro-Doppler de DISC-B MULTIPLE (solo los de ancho 61).

Cada fichero TEST<n>_<rep>_US_F<1|2>_<ACTIVIDAD>_<persona>.npy es el espectrograma de una
persona dentro de un experimento con varias personas, con forma (T, 61) y valores en [0, 1].
Los de ancho 61 son los de 64 velocidades sin las casillas centrales 31-33 (la raya de
velocidad cero). Los de ancho 57 se ignoran: no encajan con un simple recorte y parecen de
otra versión del código.

Para cada espectrograma de ancho 61:
  1. Transpone a (velocidades, tiempo) y rellena 61 -> 64 filas poniendo a cero las filas
     31-33. Así queda en el mismo formato que DISC-B SINGLE (fila i = velocidad i - 32) y los
     modelos de SINGLE se pueden usar tal cual. Las filas 31-33 son relleno: no cuentan en el
     NMSE (son las mismas que DISCB_FILAS_SIN_CENTRO de SINGLE).
  2. Corta en trozos de 64 instantes sin solapar (se descarta el último incompleto).
  3. Guarda cada trozo como tensor (1, 64, 64) en float8_e4m3fn: <espectrograma>_c<trozo>.pt

Reparto (split_discbm.csv, junto a los .pt, una fila por trozo):
  --reparto todo_test   (por defecto) todos los trozos van a "test". Sirve para probar los
                        modelos entrenados con SINGLE, que no han visto nunca MULTIPLE.
  --reparto experimento 80/10/10 por experimento (TEST<n>_<rep>), semilla fija. Todos los
                        espectrogramas de un experimento (personas y equipos F1/F2 que graban
                        a la vez la misma escena) van al mismo split. Para entrenar un modelo
                        propio más adelante.

Uso (desde giros29, que puede crear carpetas en el disco):
  python tensorizar_disc_b_multiple.py \
      --root ~/disco6g-data/datasets/DISC/disc_b/DISC_B/micro_doppler_itft \
      --out  ~/disco6g-data/datasets/DISC/disc_b/multiple/tensored/torch.float8_e4m3fn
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

N_VEL = 64
ANCHO = 61
QUITADAS = [31, 32, 33]                                   # filas de relleno (raya central)
REALES = [i for i in range(N_VEL) if i not in QUITADAS]   # las 61 filas con datos
DT = 8.9e-3                        # tiempo entre columnas (medido en SINGLE) [s]
PATRON = re.compile(r"^(TEST\d+)_(\d+)_US_(F\d)_([A-Z]+)_(\d+)\.npy$")
ACTIVIDADES = ["HANDS", "RUNNING", "SITTING", "WALKING"]
SPLITS = ["train", "val", "test"]
CSV_NOMBRE = "split_discbm.csv"


def nmse_float8(x):
    """NMSE (dB) que introduce guardar x en float8."""
    x = torch.as_tensor(x, dtype=torch.float32)
    q = x.to(torch.float8_e4m3fn).to(torch.float32)
    return 10 * np.log10(((x - q) ** 2).sum().item() / (x ** 2).sum().item())


def repartir_por_experimento(experimentos, semilla):
    """80/10/10 por experimento. Devuelve {experimento: split}."""
    exps = sorted(experimentos)
    orden = np.random.default_rng(semilla).permutation(len(exps))
    n = len(exps)
    n_test = max(1, int(round(0.1 * n)))
    n_val = max(1, int(round(0.1 * n)))
    split = {}
    for k, idx in enumerate(orden):
        split[exps[idx]] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    return split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="Carpeta micro_doppler_itft de DISC-B")
    p.add_argument("--out", required=True, help="Carpeta de salida (torch.float8_e4m3fn)")
    p.add_argument("--largo", type=int, default=64, help="Instantes por trozo")
    p.add_argument("--reparto", choices=["todo_test", "experimento"], default="todo_test")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--pdf", default="comprobacion_discbm.pdf", help="Figura de comprobación")
    p.add_argument("--sobrescribir", action="store_true",
                   help="Permite escribir en una carpeta que ya tiene .pt")
    args = p.parse_args()

    root = Path(os.path.expanduser(args.root))
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")) and not args.sobrescribir:
        raise SystemExit(f"{out} ya tiene ficheros .pt. Usa --sobrescribir si quieres rehacerlos.")

    # ---------- 1. Leer y quedarse con los de ancho 61 ----------
    espectros = {}
    ignorados = Counter()
    for f in sorted(root.glob("*.npy")):
        x = np.load(f)
        if x.ndim != 2 or x.shape[1] != ANCHO:
            ignorados[f"ancho {x.shape[-1]}"] += 1
            continue
        m = PATRON.match(f.name)
        if not m:
            print(f"[AVISO] Ancho 61 pero nombre inesperado, se ignora: {f.name}")
            ignorados["nombre raro"] += 1
            continue
        test, rep, equipo, act, persona = m.groups()
        if np.isnan(x).any():
            raise ValueError(f"{f.name} tiene NaN")
        n_trozos = x.shape[0] // args.largo
        if n_trozos == 0:
            ignorados["más corto que un trozo"] += 1
            continue
        full = np.zeros((N_VEL, x.shape[0]), dtype=np.float32)   # (64, T)
        full[REALES, :] = x.T.astype(np.float32)
        espectros[f.stem] = dict(experimento=f"{test}_{rep}", equipo=equipo, act=act,
                                 persona=int(persona), mat=full, largo=x.shape[0],
                                 n_trozos=n_trozos)
    print(f"Espectrogramas de ancho {ANCHO}: {len(espectros)} | ignorados: {dict(ignorados)}")

    # ---------- 2. Reparto ----------
    experimentos = sorted({e["experimento"] for e in espectros.values()})
    if args.reparto == "todo_test":
        split_exp = {e: "test" for e in experimentos}
    else:
        split_exp = repartir_por_experimento(experimentos, args.semilla)

    # ---------- 3. Guardar los trozos y el CSV ----------
    filas_csv = []
    trozos_split = defaultdict(Counter)
    esp_split = defaultdict(Counter)
    bloques, ejemplos = [], {}
    vecinas, resto = [], []

    for nombre in sorted(espectros):
        e = espectros[nombre]
        s = split_exp[e["experimento"]]
        esp_split[s][e["act"]] += 1
        for c in range(e["n_trozos"]):
            ini = c * args.largo
            trozo = e["mat"][:, ini:ini + args.largo]
            t = torch.from_numpy(trozo).unsqueeze(0).to(torch.float8_e4m3fn)
            fichero = f"{nombre}_c{c:03d}.pt"
            torch.save(t, out / fichero)
            filas_csv.append(dict(
                fichero=fichero, grabacion=nombre, experimento=e["experimento"],
                equipo=e["equipo"], actividad=e["act"], persona=e["persona"], trozo=c,
                col_inicio=ini, largo_original=e["largo"],
                largo_usado=e["n_trozos"] * args.largo, split=s))
            trozos_split[s][e["act"]] += 1
            bloques.append(trozo[REALES, :])
            vecinas.append(trozo[[30, 34], :].mean())
            resto.append(trozo[[i for i in REALES if i not in (30, 34)], :].mean())
            if e["act"] not in ejemplos and c == 0:
                ejemplos[e["act"]] = (fichero, t.to(torch.float32).numpy()[0])

    ruta_csv = out / CSV_NOMBRE
    with open(ruta_csv, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(filas_csv[0].keys()))
        w.writeheader()
        w.writerows(filas_csv)

    # ---------- 4. Resumen ----------
    print(f"\nTrozos guardados: {len(filas_csv)} en {out}")
    print(f"CSV del reparto ({args.reparto}): {ruta_csv}")
    print(f"Experimentos: {len(experimentos)} | por split: "
          f"{dict(Counter(split_exp.values()))}")
    for titulo, tabla in [("Espectrogramas", esp_split), ("Trozos", trozos_split)]:
        print(f"\n{titulo} por split y actividad:")
        print(f"{'':8s}" + "".join(f"{a:>9s}" for a in ACTIVIDADES) + f"{'total':>9s}")
        for s in SPLITS:
            fila = [tabla[s][a] for a in ACTIVIDADES]
            print(f"{s:8s}" + "".join(f"{n:>9d}" for n in fila) + f"{sum(fila):>9d}")
    equipos = Counter(r["equipo"] for r in filas_csv)
    print(f"\nTrozos por equipo: {dict(equipos)}")
    total = sum(e["largo"] for e in espectros.values())
    usado = sum(e["n_trozos"] * args.largo for e in espectros.values())
    print(f"Instantes usados: {usado} de {total} ({100 * usado / total:.1f} %)")
    print(f"NMSE que introduce el float8 (61 filas reales): "
          f"{nmse_float8(np.concatenate(bloques, axis=1)):.1f} dB")
    print(f"Media de las filas 30 y 34 (junto al relleno): {np.mean(vecinas):.3f} | "
          f"resto de filas reales: {np.mean(resto):.3f}")

    # ---------- 5. Figura de comprobación ----------
    acts = [a for a in ACTIVIDADES if a in ejemplos]
    fig, axes = plt.subplots(1, len(acts), figsize=(3.2 * len(acts), 3.6),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    ext = [0, args.largo * DT, -32.5, 31.5]
    for ax, a in zip(axes, acts):
        fichero, img = ejemplos[a]
        im = ax.imshow(img, origin="lower", aspect="auto", extent=ext, vmin=0, vmax=1,
                       cmap="viridis")
        ax.set_title(f"{a}\n{fichero[:-3]}", fontsize=8)
        ax.set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Casilla de velocidad (i − 32)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("DISC-B MULTIPLE (ancho 61): un trozo por actividad. "
                 "Filas 31-33 = relleno con ceros", fontsize=9)
    fig.savefig(args.pdf)
    print(f"\n--> Figura de comprobación: {args.pdf}")


if __name__ == "__main__":
    main()