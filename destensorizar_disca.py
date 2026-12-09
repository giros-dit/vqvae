#!/usr/bin/env python3
"""
Deshace el tensorizado de DISC-A y compara los espectrogramas ORIGINALES (.npy de los autores)
con los que salen de juntar los trozos reconstruidos por el VQ-VAE.

Para cada grabación:
  1. Lee sus trozos en split_disca.csv y los ordena por col_inicio.
  2. Pega los trozos (originales en float8 y reconstrucciones de cada K) uno detrás de otro
     y quita las filas de relleno 30-34 -> (T_usado, 59), el mismo formato que el .npy.
  3. Carga el .npy original (float64), le quita las filas con NaN (como el tensorizador)
     y lo recorta al mismo largo.
  4. Comprueba que los trozos originales pegados son el .npy (salvo el float8, ~ -32,5 dB).
  5. Calcula el NMSE de la grabación entera para cada K, contra el .npy original.
  6. Dibuja la grabación completa: original y una fila por K, con las costuras entre trozos
     (cada 0,55 s) y en gris lo que no se comprimió (el final de menos de 64 instantes).

Con --resumen_test hace los pasos 1-5 para TODAS las grabaciones de test (sin figuras) y da
el NMSE medio por actividad. Con --todas hace lo mismo con todas las grabaciones (train, val
y test). Con --guardar_npy guarda cada espectrograma reconstruido como .npy (T_usado, 59),
en el formato de los autores, en <out_dir>/K<K>/<grabación>.npy (para la CNN).

Uso:
  python destensorizar_disca.py                                   # 4 grabaciones de test, una por actividad
  python destensorizar_disca.py --grabaciones WALKING_1_13 --ks 512 8
  python destensorizar_disca.py --resumen_test --ks 512 256 128 64 32 16 8 4 2
  python destensorizar_disca.py --todas --guardar_npy --ks 512 256 128 64 32 16 8 4 2 \
      --out_dir ~/disco6g-data/datasets/DISC/disc_a/vqvaed_ema_espectrogramas
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_BASE_DIR, DISCA_ROOT_DIR

DISCA_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_a")
NPY_DIR = os.path.join(DISCA_DIR, "DISC_A/micro_doppler_stft")

N_VEL = 64
RELLENO = list(range(30, 35))
REALES = [i for i in range(N_VEL) if i not in RELLENO]
DT = 32 * 2.7e-4                          # s entre columnas (8,64 ms)
DV = (3e8 / 60e9) / (2 * 64 * 2.7e-4)     # m/s entre filas (0,145)
ACTIVIDADES = ["HANDS", "RUNNING", "SITTING", "WALKING"]
POR_DEFECTO = ["HANDS_1_16", "RUNNING_1_2", "SITTING_1_15", "WALKING_1_13"]


def leer_csv(tensored_dir):
    """{grabación: [filas del CSV ordenadas por col_inicio]}"""
    por_grab = defaultdict(list)
    with open(os.path.join(tensored_dir, "split_disca.csv"), newline="") as f:
        for r in csv.DictReader(f):
            por_grab[r["grabacion"]].append(r)
    for g in por_grab:
        por_grab[g].sort(key=lambda r: int(r["col_inicio"]))
    return por_grab


def cargar_trozo(path):
    """.pt (1, 64, L) en float8 -> numpy (64, L) en float32."""
    t = torch.load(path, map_location="cpu", weights_only=False)
    t = t.to(torch.float32)
    if t.ndim == 3:
        t = t[0]
    return t.numpy()


def pegar(filas, carpeta):
    """Junta los trozos de una grabación -> (59, T_usado) solo con las filas reales."""
    trozos = [cargar_trozo(os.path.join(carpeta, r["fichero"])) for r in filas]
    completo = np.concatenate(trozos, axis=1)                       # (64, T_usado)
    return completo[REALES, :].astype(np.float64)


def npy_original(npy_dir, grabacion):
    """.npy de los autores (T, 59), sin las filas con NaN -> (59, T_limpio) en float64."""
    x = np.load(os.path.join(npy_dir, f"{grabacion}.npy")).astype(np.float64)
    x = x[~np.isnan(x).any(axis=1)]
    return x.T


def nmse_lineal(orig, recon):
    return float(np.sum((orig - recon) ** 2) / np.sum(orig ** 2))


def db(x):
    return 10 * np.log10(x)


def procesar(grabacion, filas, args):
    """Devuelve el original completo, su largo usado, la comprobación del float8 y {K: (recon, nmse)}."""
    orig = npy_original(args.npy_dir, grabacion)                    # (59, T_limpio)
    largo_limpio = int(filas[0]["largo_limpio"])
    if orig.shape[1] != largo_limpio:
        print(f"[AVISO] {grabacion}: el .npy limpio tiene {orig.shape[1]} instantes "
              f"y el CSV dice {largo_limpio}")
    usado = int(filas[0]["largo_usado"])
    orig_usado = orig[:, :usado]

    pegado_f8 = pegar(filas, args.tensored_dir)                     # trozos originales en float8
    if pegado_f8.shape != orig_usado.shape:
        raise ValueError(f"{grabacion}: trozos pegados {pegado_f8.shape} y .npy {orig_usado.shape}")
    comprobacion = db(nmse_lineal(orig_usado, pegado_f8))

    recons = {}
    for k in args.ks:
        carpeta = os.path.join(args.recon_dir, f"torch.float8_e4m3fn_{k}")
        if not os.path.isdir(carpeta):
            print(f"[AVISO] No existe {carpeta}")
            continue
        rec = pegar(filas, carpeta)
        recons[k] = (rec, nmse_lineal(orig_usado, rec))
    return orig, usado, comprobacion, recons


def figura(grabacion, filas, orig, usado, recons, salida):
    n_t = orig.shape[1]
    t_fin = n_t * DT
    paneles = [("Original (.npy)", orig, None)]
    for k, (rec, n) in recons.items():
        completo = np.full_like(orig, np.nan)                       # lo no comprimido en gris
        completo[:, :usado] = rec
        paneles.append((f"K = {k}  ({db(n):.1f} dB)", completo, n))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    ancho = min(18, max(8, 1.2 * t_fin + 2))
    fig, axes = plt.subplots(len(paneles), 1, figsize=(ancho, 1.55 * len(paneles) + 0.6),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    v = (np.arange(N_VEL) - 32) * DV
    for ax, (titulo, m59, _) in zip(axes, paneles):
        img = np.full((N_VEL, n_t), np.nan)                          # filas 30-34 en gris (quitadas)
        img[REALES, :] = m59
        im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1,
                       interpolation="nearest",
                       extent=[0, t_fin, v[0] - DV / 2, v[-1] + DV / 2])
        for r in filas[1:]:                                          # costuras entre trozos
            ax.axvline(int(r["col_inicio"]) * DT, color="white", lw=0.6, ls=":", alpha=0.7)
        if usado < n_t:
            ax.axvline(usado * DT, color="red", lw=0.8, ls="--")
        ax.set_ylabel("Vel. (m/s)", fontsize=8)
        ax.set_title(titulo, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Tiempo (s)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Valor normalizado")
    fig.suptitle(f"{grabacion} ({filas[0]['split']}): {len(filas)} trozos de 0,55 s; "
                 f"líneas blancas = costuras; gris final = no comprimido", fontsize=9)
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grabaciones", nargs="+", default=POR_DEFECTO)
    p.add_argument("--ks", type=int, nargs="+", default=[512, 128, 32, 8, 2])
    p.add_argument("--quantizer", default="ema", choices=["ema", "original"])
    p.add_argument("--npy_dir", default=NPY_DIR, help="Carpeta micro_doppler_stft con los .npy")
    p.add_argument("--tensored_dir", default=DISCA_ROOT_DIR)
    p.add_argument("--recon_dir", default=None,
                   help="Por defecto <DISC/disc_a>/vqvaed_<quantizer>")
    p.add_argument("--out_dir", default=None, help="Por defecto <QUANTIZER>/DISCA/grabaciones")
    p.add_argument("--resumen_test", action="store_true",
                   help="NMSE de todas las grabaciones de test, por actividad (sin figuras)")
    p.add_argument("--todas", action="store_true",
                   help="Todas las grabaciones (train, val y test), sin figuras")
    p.add_argument("--guardar_npy", action="store_true",
                   help="Guarda las reconstrucciones como .npy (T_usado, 59) en <out_dir>/K<K>/")
    args = p.parse_args()
    args.out_dir = os.path.expanduser(args.out_dir) if args.out_dir else None
    sin_figuras = args.resumen_test or args.todas

    if args.recon_dir is None:
        args.recon_dir = os.path.join(DISCA_DIR, f"vqvaed_{args.quantizer}")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.quantizer.upper(), "DISCA", "grabaciones")
    os.makedirs(args.out_dir, exist_ok=True)

    por_grab = leer_csv(args.tensored_dir)
    if args.todas:
        grabaciones = sorted(por_grab)
    elif args.resumen_test:
        grabaciones = sorted(g for g, f in por_grab.items() if f[0]["split"] == "test")
    else:
        grabaciones = args.grabaciones
    print(f"--> {len(grabaciones)} grabaciones | K = {args.ks} | reconstrucciones en {args.recon_dir}")

    nmse_por_act = defaultdict(lambda: defaultdict(list))            # [K][actividad] -> lista
    comprobaciones = []
    for g in grabaciones:
        if g not in por_grab:
            print(f"[AVISO] {g} no está en split_disca.csv (¿descartada por corta?)")
            continue
        filas = por_grab[g]
        orig, usado, comp, recons = procesar(g, filas, args)
        comprobaciones.append(comp)
        act = filas[0]["actividad"]
        for k, (rec, n) in recons.items():
            nmse_por_act[k][act].append(n)
            if args.guardar_npy:
                carpeta = os.path.join(args.out_dir, f"K{k}")
                os.makedirs(carpeta, exist_ok=True)
                np.save(os.path.join(carpeta, f"{g}.npy"), rec.T.astype(np.float32))

        if not sin_figuras:
            linea = "  ".join(f"K={k}: {db(n):6.2f} dB" for k, (_, n) in recons.items())
            print(f"\n{g} ({filas[0]['split']}): {orig.shape[1]} instantes ({orig.shape[1] * DT:.2f} s), "
                  f"{len(filas)} trozos, comprimidos {usado} ({100 * usado / orig.shape[1]:.0f} %)")
            print(f"  comprobación (trozos originales pegados vs .npy): {comp:.1f} dB")
            print(f"  NMSE de la grabación entera: {linea}")
            salida = os.path.join(args.out_dir, f"grabacion_{g}_{args.quantizer}.pdf")
            figura(g, filas, orig, usado, recons, salida)
            print(f"  --> {salida}")

    if comprobaciones:
        print(f"\nComprobación del destensorizado: entre {min(comprobaciones):.1f} y "
              f"{max(comprobaciones):.1f} dB (solo el error del float8, debería ser ~ -32 dB)")

    if sin_figuras:
        conjunto = "todas (train + val + test)" if args.todas else "test"
        print(f"\nNMSE medio por grabación (lineal y luego dB), grabaciones enteras de {conjunto}:")
        print(f"{'K':>5}" + "".join(f"{a:>10}" for a in ACTIVIDADES) + f"{'todas':>10}")
        for k in args.ks:
            if k not in nmse_por_act:
                continue
            fila = []
            for a in ACTIVIDADES:
                v = nmse_por_act[k].get(a, [])
                fila.append(f"{db(np.mean(v)):>10.2f}" if v else f"{'-':>10}")
            todas = [n for a in nmse_por_act[k] for n in nmse_por_act[k][a]]
            print(f"{k:>5}" + "".join(fila) + f"{db(np.mean(todas)):>10.2f}")
        n_por_act = {a: len(nmse_por_act[args.ks[0]].get(a, [])) for a in ACTIVIDADES}
        print(f"Grabaciones por actividad: {n_por_act}")

    if args.guardar_npy:
        print(f"\n.npy reconstruidos en {args.out_dir}/K<K>/")


if __name__ == "__main__":
    main()