#!/usr/bin/env python3
"""
Deshace el tensorizado de DISC-A, DISC-B SINGLE o DISC-B MULTIPLE y compara los espectrogramas ORIGINALES (.npy de los
autores) con los que salen de juntar los trozos reconstruidos por el VQ-VAE.

Para cada grabación:
  1. Lee sus trozos en el CSV del reparto y los ordena por col_inicio.
  2. Pega los trozos (originales en float8 y reconstrucciones de cada K) uno detrás de otro.
     DISC-A: quita las filas de relleno 30-34 -> (T_usado, 59), el formato del .npy.
     DISC-B: deja las 64 filas, que son todas datos -> (T_usado, 64), el formato del .npy.
     DISC-B MULTIPLE: quita las filas de relleno 31-33 -> (T_usado, 61), el formato del .npy.
  3. Carga el .npy original (float64), le quita las filas con NaN (como el tensorizador)
     y lo recorta al mismo largo.
  4. Comprueba que los trozos originales pegados son el .npy (salvo el float8, ~ -32 dB).
  5. Calcula el NMSE de la grabación entera para cada K, contra el .npy original.
     DISC-A: con las 59 velocidades reales.
     DISC-B: sin la raya de velocidad cero (filas 31-33) y, además, con las 64 filas.
     DISC-B MULTIPLE: con las 61 velocidades reales (todas las del .npy).
  6. Dibuja la grabación completa: original y una fila por K, con las costuras entre trozos
     y en gris lo que no se comprimió (el final de menos de 64 instantes).

Con --resumen_test hace los pasos 1-5 para todas las grabaciones de test (sin figuras) y da el
NMSE medio por actividad. Con --todas hace lo mismo con todas las grabaciones (train, val y
test). Con --guardar_npy guarda cada espectrograma reconstruido como .npy, en el formato de
los autores, en <out_dir>/K<K>/<grabación>.npy (para la CNN).

Uso (desde giros29):
  python destensorizar_disc.py --dataset DISCB
  python destensorizar_disc.py --dataset DISCB --resumen_test --ks 512 256 128 64 32 16 8 4 2
  python destensorizar_disc.py --dataset DISCBM --resumen_test --quantizer ema \
      --ks 512 256 128 64 32 16 8 4 2
  python destensorizar_disc.py --dataset DISCB --todas --guardar_npy --ks 512 256 128 64 32 16 8 4 2 \
      --out_dir ~/disco6g-data/datasets/DISC/disc_b/single/vqvaed_ema_espectrogramas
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

from config import DATA_BASE_DIR, DISCA_ROOT_DIR, DISCB_ROOT_DIR, DISCBM_ROOT_DIR

N_VEL = 64
DISC = os.path.join(DATA_BASE_DIR, "datasets/DISC")

# Configuración de cada dataset
#   filas      -> filas de los tensores (64) que forman el espectrograma de los autores
#   medida     -> filas (dentro de 'filas') que cuentan en el NMSE principal
#   medida_alt -> filas (dentro de 'filas') de la segunda medida, o None
#   dt         -> segundos entre columnas (para los ejes de la figura)
#   recon      -> carpeta de las reconstrucciones dentro de 'base' ({q} = cuantizador)
#   out_sub    -> subcarpeta de las figuras dentro de <QUANTIZER>/
DATASETS = {
    "DISCA": dict(
        tensored=DISCA_ROOT_DIR, csv="split_disca.csv",
        npy=os.path.join(DISC, "disc_a/DISC_A/micro_doppler_stft"),
        base=os.path.join(DISC, "disc_a"),
        filas=[i for i in range(N_VEL) if i not in range(30, 35)],
        medida=None, medida_alt=None,
        nombre_medida="59 velocidades reales", nombre_alt=None,
        dt=32 * 2.7e-4,
        actividades=["HANDS", "RUNNING", "SITTING", "WALKING"],
        por_defecto=["HANDS_1_16", "RUNNING_1_2", "SITTING_1_15", "WALKING_1_13"]),
    "DISCB": dict(
        tensored=DISCB_ROOT_DIR, csv="split_discb.csv",
        npy=os.path.join(DISC, "disc_b/DISC_B/micro_doppler_itft"),
        base=os.path.join(DISC, "disc_b", "single"),
        filas=list(range(N_VEL)),
        medida=[i for i in range(N_VEL) if i not in (31, 32, 33)], medida_alt=list(range(N_VEL)),
        nombre_medida="sin la raya central (filas 31-33)", nombre_alt="con las 64 filas",
        dt=8.9e-3, out_sub="DISCB/single",
        actividades=["HANDS", "RUNNING", "SITTING", "STANDING", "WALKING"],
        por_defecto=["TEST1_17_US_F2", "TEST2_20_US_F2", "TEST3_20_US_F2",
                     "TEST4_25_US_F2", "TEST5_18_US_F2"]),
    # MULTIPLE (ancho 61): reconstruido con los modelos de SINGLE. Todos los trozos son de test.
    "DISCBM": dict(
        tensored=DISCBM_ROOT_DIR, csv="split_discbm.csv",
        npy=os.path.join(DISC, "disc_b/DISC_B/micro_doppler_itft"),
        base=os.path.join(DISC, "disc_b", "multiple"),
        recon="vqvaed_modelo_single_{q}",
        filas=[i for i in range(N_VEL) if i not in (31, 32, 33)],
        medida=None, medida_alt=None,
        nombre_medida="61 velocidades reales (sin el relleno 31-33)", nombre_alt=None,
        dt=8.9e-3, out_sub="DISCB/multiple",
        actividades=["HANDS", "RUNNING", "SITTING", "WALKING"],
        por_defecto=["TEST16_1_US_F2_HANDS_5", "TEST12_1_US_F1_RUNNING_1",
                     "TEST12_1_US_F1_SITTING_3", "TEST13_1_US_F1_WALKING_1"]),
}


def leer_csv(tensored_dir, nombre_csv):
    """{grabación: [filas del CSV ordenadas por col_inicio]}"""
    por_grab = defaultdict(list)
    with open(os.path.join(tensored_dir, nombre_csv), newline="") as f:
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


def pegar(filas_csv, carpeta, filas):
    """Junta los trozos de una grabación -> (len(filas), T_usado)."""
    trozos = [cargar_trozo(os.path.join(carpeta, r["fichero"])) for r in filas_csv]
    completo = np.concatenate(trozos, axis=1)                       # (64, T_usado)
    return completo[filas, :].astype(np.float64)


def npy_original(npy_dir, grabacion):
    """.npy de los autores (T, W), sin las filas con NaN -> (W, T_limpio) en float64."""
    x = np.load(os.path.join(npy_dir, f"{grabacion}.npy")).astype(np.float64)
    x = x[~np.isnan(x).any(axis=1)]
    return x.T


def nmse_lineal(orig, recon, filas=None):
    if filas is not None:
        orig, recon = orig[filas], recon[filas]
    return float(np.sum((orig - recon) ** 2) / np.sum(orig ** 2))


def db(x):
    return 10 * np.log10(x)


def procesar(grabacion, filas_csv, cfg, args):
    """Original completo, largo usado, comprobación del float8 y {K: (recon, nmse, nmse_alt)}."""
    orig = npy_original(cfg["npy"], grabacion)                      # (W, T_limpio)
    if orig.shape[0] != len(cfg["filas"]):
        raise ValueError(f"{grabacion}: el .npy tiene {orig.shape[0]} velocidades, "
                         f"se esperaban {len(cfg['filas'])}")
    largo_limpio = int(filas_csv[0].get("largo_limpio") or filas_csv[0]["largo_original"])
    if orig.shape[1] != largo_limpio:
        print(f"[AVISO] {grabacion}: el .npy limpio tiene {orig.shape[1]} instantes "
              f"y el CSV dice {largo_limpio}")
    usado = int(filas_csv[0]["largo_usado"])
    orig_usado = orig[:, :usado]

    pegado_f8 = pegar(filas_csv, cfg["tensored"], cfg["filas"])     # trozos originales (float8)
    if pegado_f8.shape != orig_usado.shape:
        raise ValueError(f"{grabacion}: trozos pegados {pegado_f8.shape} y .npy {orig_usado.shape}")
    comprobacion = db(nmse_lineal(orig_usado, pegado_f8))

    recons = {}
    for k in args.ks:
        carpeta = os.path.join(args.recon_dir, f"torch.float8_e4m3fn_{k}")
        if not os.path.isdir(carpeta):
            print(f"[AVISO] No existe {carpeta}")
            continue
        rec = pegar(filas_csv, carpeta, cfg["filas"])
        n = nmse_lineal(orig_usado, rec, cfg["medida"])
        n_alt = nmse_lineal(orig_usado, rec, cfg["medida_alt"]) if cfg["medida_alt"] else None
        recons[k] = (rec, n, n_alt)
    return orig, usado, comprobacion, recons


def figura(grabacion, filas_csv, orig, usado, recons, cfg, salida):
    n_t = orig.shape[1]
    dt = cfg["dt"]
    dv = (3e8 / 60e9) / (2 * 64 * (dt / 32))
    t_fin = n_t * dt
    paneles = [("Original (.npy)", orig)]
    for k, (rec, n, _) in recons.items():
        completo = np.full_like(orig, np.nan)                       # lo no comprimido en gris
        completo[:, :usado] = rec
        paneles.append((f"K = {k}  ({db(n):.1f} dB)", completo))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    ancho = min(18, max(8, 1.2 * t_fin + 2))
    fig, axes = plt.subplots(len(paneles), 1, figsize=(ancho, 1.55 * len(paneles) + 0.6),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (titulo, m) in zip(axes, paneles):
        img = np.full((N_VEL, n_t), np.nan)                         # filas quitadas en gris (DISC-A)
        img[cfg["filas"], :] = m
        im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1,
                       interpolation="nearest",
                       extent=[0, t_fin, -32.5 * dv, 31.5 * dv])
        for r in filas_csv[1:]:                                     # costuras entre trozos
            ax.axvline(int(r["col_inicio"]) * dt, color="white", lw=0.6, ls=":", alpha=0.7)
        if usado < n_t:
            ax.axvline(usado * dt, color="red", lw=0.8, ls="--")
        ax.set_ylabel("Vel. (m/s)", fontsize=8)
        ax.set_title(titulo, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Tiempo (s)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Valor normalizado")
    fig.suptitle(f"{grabacion} ({filas_csv[0]['split']}): {len(filas_csv)} trozos; NMSE "
                 f"{cfg['nombre_medida']}; líneas blancas = costuras; gris final = no comprimido",
                 fontsize=9)
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)


def tabla(titulo, nmse_por_act, ks, actividades):
    print(f"\n{titulo}")
    print(f"{'K':>5}" + "".join(f"{a:>10}" for a in actividades) + f"{'todas':>10}")
    for k in ks:
        if k not in nmse_por_act:
            continue
        fila = []
        for a in actividades:
            v = nmse_por_act[k].get(a, [])
            fila.append(f"{db(np.mean(v)):>10.2f}" if v else f"{'-':>10}")
        todas = [n for a in nmse_por_act[k] for n in nmse_por_act[k][a]]
        print(f"{k:>5}" + "".join(fila) + f"{db(np.mean(todas)):>10.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=DATASETS.keys())
    p.add_argument("--grabaciones", nargs="+", default=None,
                   help="Por defecto, una grabación de test por actividad")
    p.add_argument("--ks", type=int, nargs="+", default=[512, 128, 32, 8, 2])
    p.add_argument("--quantizer", default="ema", choices=["ema", "original"])
    p.add_argument("--recon_dir", default=None,
                   help="Por defecto <DISC/disc_x>/vqvaed_<quantizer>")
    p.add_argument("--out_dir", default=None,
                   help="Por defecto <QUANTIZER>/<DATASET>/grabaciones")
    p.add_argument("--resumen_test", action="store_true",
                   help="NMSE de todas las grabaciones de test, por actividad (sin figuras)")
    p.add_argument("--todas", action="store_true",
                   help="Todas las grabaciones (train, val y test), sin figuras")
    p.add_argument("--guardar_npy", action="store_true",
                   help="Guarda las reconstrucciones como .npy (formato de los autores) en <out_dir>/K<K>/")
    args = p.parse_args()

    cfg = DATASETS[args.dataset]
    sin_figuras = args.resumen_test or args.todas
    if args.recon_dir is None:
        args.recon_dir = os.path.join(cfg["base"],
                                      cfg.get("recon", "vqvaed_{q}").format(q=args.quantizer))
    args.out_dir = os.path.expanduser(args.out_dir) if args.out_dir else \
        os.path.join(args.quantizer.upper(), cfg.get("out_sub", args.dataset), "grabaciones")
    os.makedirs(args.out_dir, exist_ok=True)

    por_grab = leer_csv(cfg["tensored"], cfg["csv"])
    if args.todas:
        grabaciones = sorted(por_grab)
    elif args.resumen_test:
        grabaciones = sorted(g for g, f in por_grab.items() if f[0]["split"] == "test")
    else:
        grabaciones = args.grabaciones or cfg["por_defecto"]
    print(f"--> {args.dataset}: {len(grabaciones)} grabaciones | K = {args.ks} | "
          f"reconstrucciones en {args.recon_dir}")
    print(f"--> NMSE principal: {cfg['nombre_medida']}"
          + (f" | segunda medida: {cfg['nombre_alt']}" if cfg["nombre_alt"] else ""))

    nmse_act = defaultdict(lambda: defaultdict(list))               # [K][actividad] -> lista
    nmse_act_alt = defaultdict(lambda: defaultdict(list))
    comprobaciones = []
    for g in grabaciones:
        if g not in por_grab:
            print(f"[AVISO] {g} no está en {cfg['csv']}")
            continue
        filas_csv = por_grab[g]
        orig, usado, comp, recons = procesar(g, filas_csv, cfg, args)
        comprobaciones.append(comp)
        act = filas_csv[0]["actividad"]
        for k, (rec, n, n_alt) in recons.items():
            nmse_act[k][act].append(n)
            if n_alt is not None:
                nmse_act_alt[k][act].append(n_alt)
            if args.guardar_npy:
                carpeta = os.path.join(args.out_dir, f"K{k}")
                os.makedirs(carpeta, exist_ok=True)
                np.save(os.path.join(carpeta, f"{g}.npy"), rec.T.astype(np.float32))

        if not sin_figuras:
            print(f"\n{g} ({filas_csv[0]['split']}, {act}): {orig.shape[1]} instantes "
                  f"({orig.shape[1] * cfg['dt']:.2f} s), {len(filas_csv)} trozos, "
                  f"comprimidos {usado} ({100 * usado / orig.shape[1]:.0f} %)")
            print(f"  comprobación (trozos originales pegados vs .npy): {comp:.1f} dB")
            print("  NMSE de la grabación entera, " + cfg["nombre_medida"] + ": "
                  + "  ".join(f"K={k}: {db(n):6.2f} dB" for k, (_, n, _) in recons.items()))
            if cfg["nombre_alt"]:
                print("  NMSE de la grabación entera, " + cfg["nombre_alt"] + ": "
                      + "  ".join(f"K={k}: {db(na):6.2f} dB" for k, (_, _, na) in recons.items()))
            salida = os.path.join(args.out_dir, f"grabacion_{g}_{args.quantizer}.pdf")
            figura(g, filas_csv, orig, usado, recons, cfg, salida)
            print(f"  --> {salida}")

    if comprobaciones:
        print(f"\nComprobación del destensorizado: entre {min(comprobaciones):.1f} y "
              f"{max(comprobaciones):.1f} dB (solo el error del float8, debería ser ~ -32 dB)")

    if sin_figuras:
        conjunto = "todas (train + val + test)" if args.todas else "test"
        tabla(f"NMSE medio por grabación (lineal y luego dB), grabaciones enteras de {conjunto}, "
              f"{cfg['nombre_medida']}:", nmse_act, args.ks, cfg["actividades"])
        if cfg["nombre_alt"]:
            tabla(f"Lo mismo, {cfg['nombre_alt']}:", nmse_act_alt, args.ks, cfg["actividades"])
        primer_k = next(iter(nmse_act), None)
        if primer_k is not None:
            n_por_act = {a: len(nmse_act[primer_k].get(a, [])) for a in cfg["actividades"]}
            print(f"Grabaciones por actividad: {n_por_act}")

    if args.guardar_npy:
        print(f"\n.npy reconstruidos en {args.out_dir}/K<K>/")


if __name__ == "__main__":
    main()