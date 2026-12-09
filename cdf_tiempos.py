#!/usr/bin/env python3
"""
Función de distribución acumulada (CDF) de los tiempos de compresión y descompresión por CSI.

Lee los CSV tiempos_*_cuda.csv del VQ-VAE y del VQGAN (por defecto, solo el VQGAN ×4) y dibuja,
para cada modelo, la proporción de medidas que tardan como mucho cada tiempo. Marca la mediana
(línea discontinua) y el p95 (línea de puntos).

Uso:
  python cdf_tiempos.py --vqgan_dir ~/Documentos/vqgan/tiempos
  python cdf_tiempos.py --vqgan_dir ~/Documentos/vqgan/tiempos --vqgan_reduccion 16
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

PATRON = re.compile(r"tiempos_(.+)_x(\d+)_K(\d+)_(cuda|cpu)\.csv$")


def leer_tiempos(carpeta, dispositivo="cuda", reduccion=None):
    """(tiempos de comprimir, tiempos de descomprimir, nº de modelos) de una carpeta."""
    comp, desc, n_modelos = [], [], 0
    for ruta in sorted(glob.glob(os.path.join(os.path.expanduser(carpeta),
                                              f"tiempos_*_{dispositivo}.csv"))):
        m = PATRON.search(os.path.basename(ruta))
        if not m or (reduccion is not None and int(m.group(2)) != reduccion):
            continue
        t = pd.read_csv(ruta)
        comp.append(t["comprimir_ms"].to_numpy())
        desc.append(t["descomprimir_ms"].to_numpy())
        n_modelos += 1
    if n_modelos == 0:
        return None
    return np.concatenate(comp), np.concatenate(desc), n_modelos


def ejes_log(ax):
    """Eje X logarítmico con marcas legibles (0,4 · 1 · 2 · 5 …) y coma decimal."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="tiempos_vqvae", help="Carpeta con los CSV del VQ-VAE")
    p.add_argument("--vqgan_dir", default=None, help="Carpeta con los CSV del VQGAN (opcional)")
    p.add_argument("--vqgan_reduccion", type=int, default=4, choices=[4, 16],
                   help="Reducción del VQGAN a comparar (por defecto 4)")
    p.add_argument("--dispositivo", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--output", default=None)
    args = p.parse_args()

    series = []
    vqvae = leer_tiempos(args.dir, args.dispositivo)
    if vqvae is None:
        raise SystemExit(f"No hay ficheros tiempos_*_{args.dispositivo}.csv en {args.dir}")
    series.append(("VQ-VAE ×4", "tab:blue", vqvae))
    if args.vqgan_dir:
        vqgan = leer_tiempos(args.vqgan_dir, args.dispositivo, args.vqgan_reduccion)
        if vqgan is None:
            print(f"[AVISO] No hay tiempos del VQGAN ×{args.vqgan_reduccion} en {args.vqgan_dir}")
        else:
            series.append((f"VQGAN ×{args.vqgan_reduccion}", "tab:red", vqgan))

    if args.output is None:
        sufijo = f"_vqvae_vs_vqgan_x{args.vqgan_reduccion}" if len(series) > 1 else "_vqvae"
        args.output = os.path.join(args.dir, f"tiempos_cdf{sufijo}.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for j, (ax, nom) in enumerate(zip(axes, ["Comprimir", "Descomprimir"])):
        print(f"\n{nom}:")
        for etiqueta, color, datos in series:
            v = np.sort(datos[j])
            mediana, p95 = np.median(v), np.percentile(v, 95)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, linewidth=1.5,
                    label=f"{etiqueta} (mediana = {mediana:.2f} ms, p95 = {p95:.2f} ms)")
            ax.axvline(mediana, color=color, linestyle="--", linewidth=1)
            ax.axvline(p95, color=color, linestyle=":", linewidth=1)
            print(f"  {etiqueta:10s}: {len(v)} medidas de {datos[2]} modelos | media {v.mean():.3f} | "
                  f"mediana {mediana:.3f} | p95 {p95:.3f} | máx {v.max():.3f} ms")
        ax.axhline(0.95, color="0.6", linestyle=":", linewidth=0.8)
        ejes_log(ax)
        ax.set_title(nom)
        ax.set_xlabel("Tiempo por CSI (ms, escala log.)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center right")
    axes[0].set_ylabel("Proporción de medidas")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"\n--> Guardado en: {args.output}")


if __name__ == "__main__":
    main()