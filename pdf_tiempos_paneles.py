#!/usr/bin/env python3
"""
Función de densidad de probabilidad (PDF) de los tiempos por CSI, un panel por modelo.

Figura de 2 x 2: una fila por modelo (VQ-VAE y VQGAN) y una columna para comprimir y otra
para descomprimir. Cada panel tiene su propio eje lineal en ms, de modo que el área bajo la
curva es la probabilidad (vale 1 en cada panel).

  - Barras: histograma de densidad, n_j / (n · Δt), en 1/ms.
  - Línea: estimación por núcleos gaussianos (KDE), ancho de Silverman × --bw.
  - Líneas verticales: mediana (discontinua) y p95 (de puntos), calculadas sobre las medidas.

Uso:
  python pdf_tiempos_paneles.py --vqgan_dir ~/Documentos/vqgan/tiempos --vqgan_reduccion 4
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
from matplotlib.ticker import FuncFormatter

PATRON = re.compile(r"tiempos_(.+)_x(\d+)_K(\d+)_(cuda|cpu)\.csv$")
coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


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


def ancho_silverman(v):
    """0,9 · min(σ, IQR/1,34) · n^(-1/5)."""
    sigma = v.std()
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    escala = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    return 0.9 * escala * len(v) ** (-1 / 5)


def kde(v, x, h):
    """Densidad por núcleos gaussianos de ancho h en los puntos x (1/ms)."""
    f = np.zeros_like(x)
    for trozo in np.array_split(v, max(1, len(v) // 500)):
        u = (x[:, None] - trozo[None, :]) / h
        f += np.exp(-0.5 * u ** 2).sum(axis=1)
    return f / (len(v) * h * np.sqrt(2 * np.pi))


def panel(ax, v, color, bins, bw):
    """Dibuja la PDF de v en ax y devuelve (área del histograma, área del KDE, h)."""
    margen = 0.03 * (v.max() - v.min())
    lo, hi = v.min() - margen, v.max() + margen
    bordes = np.linspace(lo, hi, bins + 1)
    dens, _ = np.histogram(v, bins=bordes, density=True)
    ax.stairs(dens, bordes, fill=True, alpha=0.25, color=color)

    h = ancho_silverman(v) * bw
    x = np.linspace(lo - 3 * h, hi + 3 * h, 2000)
    f = kde(v, x, h)
    ax.plot(x, f, color=color, linewidth=1.5)

    mediana, p95 = np.median(v), np.percentile(v, 95)
    ax.axvline(mediana, color="black", linestyle="--", linewidth=1)
    ax.axvline(p95, color="black", linestyle=":", linewidth=1)
    texto = (f"media = {v.mean():.2f} ms\nmediana = {mediana:.2f} ms\n"
             f"p95 = {p95:.2f} ms\nmáx = {v.max():.2f} ms").replace(".", ",")
    ax.text(0.97, 0.95, texto, transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="0.8"))

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, max(dens.max(), f.max()) * 1.1)
    ax.xaxis.set_major_formatter(coma)
    ax.yaxis.set_major_formatter(coma)
    ax.grid(alpha=0.3)
    return np.sum(dens * np.diff(bordes)), np.trapezoid(f, x), h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="tiempos_vqvae", help="Carpeta con los CSV del VQ-VAE")
    p.add_argument("--vqgan_dir", default=None, help="Carpeta con los CSV del VQGAN (opcional)")
    p.add_argument("--vqgan_reduccion", type=int, default=4, choices=[4, 16],
                   help="Reducción del VQGAN a comparar (por defecto 4)")
    p.add_argument("--dispositivo", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--bins", type=int, default=60, help="Intervalos del histograma en cada panel")
    p.add_argument("--bw", type=float, default=1.0,
                   help="Factor sobre el ancho de Silverman (>1 suaviza, <1 da más detalle)")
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
        args.output = os.path.join(args.dir, f"tiempos_densidad_paneles{sufijo}.pdf")

    fig, axes = plt.subplots(len(series), 2, figsize=(11, 3.2 * len(series)),
                             squeeze=False, constrained_layout=True)
    for i, (etiqueta, color, datos) in enumerate(series):
        print(f"\n{etiqueta} ({datos[2]} modelos):")
        for j, nom in enumerate(["Comprimir", "Descomprimir"]):
            ax = axes[i, j]
            v = datos[j]
            a_h, a_k, h = panel(ax, v, color, args.bins, args.bw)
            ax.set_title(f"{etiqueta}: {nom.lower()}")
            if i == len(series) - 1:
                ax.set_xlabel("Tiempo por CSI (ms)")
            if j == 0:
                ax.set_ylabel("Densidad de prob. (1/ms)")
            print(f"  {nom:12s}: {len(v)} medidas | media {v.mean():.3f} | mediana {np.median(v):.3f} | "
                  f"p95 {np.percentile(v, 95):.3f} | máx {v.max():.3f} ms | h = {h * 1000:.1f} µs | "
                  f"área histograma = {a_h:.3f} | área KDE = {a_k:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"\n--> Guardado en: {args.output}")


if __name__ == "__main__":
    main()