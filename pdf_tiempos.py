#!/usr/bin/env python3
"""
Función de densidad de probabilidad (PDF) de los tiempos de compresión y descompresión.

Lee los CSV tiempos_*_cuda.csv del VQ-VAE (y, opcionalmente, del VQGAN) y estima la PDF de
dos formas:
  - histograma de densidad: n_j / (n · Δt_j), en 1/ms (el área de las barras vale 1);
  - estimación por núcleos (KDE) gaussiana con ancho de Silverman (el área de la curva vale 1).
Marca la mediana (línea discontinua) y el p95 (línea de puntos), calculados sobre las medidas.

Uso:
  python pdf_tiempos.py --vqgan_dir ~/Documentos/vqgan/tiempos --vqgan_reduccion 4
  python pdf_tiempos.py --vqgan_dir ~/Documentos/vqgan/tiempos --separar_vqgan --logy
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
    """Medidas de una carpeta (opcionalmente solo de una reducción):
    (tiempos de comprimir, tiempos de descomprimir, nº de modelos)."""
    comp, desc, n_modelos = [], [], 0
    for ruta in sorted(glob.glob(os.path.join(os.path.expanduser(carpeta),
                                              f"tiempos_*_{dispositivo}.csv"))):
        m = PATRON.search(os.path.basename(ruta))
        if not m:
            continue
        if reduccion is not None and int(m.group(2)) != reduccion:
            continue
        t = pd.read_csv(ruta)
        comp.append(t["comprimir_ms"].to_numpy())
        desc.append(t["descomprimir_ms"].to_numpy())
        n_modelos += 1
    if n_modelos == 0:
        return None
    return np.concatenate(comp), np.concatenate(desc), n_modelos


def ancho_silverman(v):
    """Ancho de banda de Silverman: 0,9 · min(σ, IQR/1,34) · n^(-1/5)."""
    sigma = v.std()
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    escala = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    return 0.9 * escala * len(v) ** (-1 / 5)


def kde(v, x, h):
    """Densidad estimada por núcleos gaussianos de ancho h en los puntos x (1/ms)."""
    f = np.zeros_like(x)
    for trozo in np.array_split(v, max(1, len(v) // 500)):   # por trozos, para no gastar memoria
        u = (x[:, None] - trozo[None, :]) / h
        f += np.exp(-0.5 * u ** 2).sum(axis=1)
    return f / (len(v) * h * np.sqrt(2 * np.pi))


def ejes_log(ax):
    """Eje X logarítmico con marcas legibles (0,4 · 1 · 2 · 5 …) y coma decimal."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(NullFormatter())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="tiempos_vqvae", help="Carpeta con los CSV del VQ-VAE")
    p.add_argument("--vqgan_dir", default=None, help="Carpeta con los CSV del VQGAN (opcional)")
    p.add_argument("--vqgan_reduccion", type=int, default=None, choices=[4, 16],
                   help="Usar solo los tiempos del VQGAN con esta reducción")
    p.add_argument("--separar_vqgan", action="store_true",
                   help="Dibujar el VQGAN ×4 y el ×16 como series distintas")
    p.add_argument("--dispositivo", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--bins", type=int, default=80, help="Número de intervalos del histograma")
    p.add_argument("--logy", action="store_true", help="Eje vertical en escala logarítmica")
    p.add_argument("--sin_histograma", action="store_true", help="Dibujar solo la curva KDE")
    p.add_argument("--output", default=None,
                   help="Por defecto: <dir>/tiempos_densidad_vqvae_vs_vqgan[_x4|_x16|_sep].pdf")
    args = p.parse_args()

    # ---------- Series a dibujar ----------
    series = []
    vqvae = leer_tiempos(args.dir, args.dispositivo)
    if vqvae is None:
        raise SystemExit(f"No hay ficheros tiempos_*_{args.dispositivo}.csv en {args.dir}")
    series.append(("VQ-VAE ×4", "tab:blue", vqvae))

    if args.vqgan_dir:
        if args.separar_vqgan:
            grupos = [(4, "VQGAN ×4", "tab:red"), (16, "VQGAN ×16", "tab:orange")]
        else:
            red = args.vqgan_reduccion
            grupos = [(red, f"VQGAN ×{red}" if red else "VQGAN", "tab:red")]
        for red, etiqueta, color in grupos:
            datos = leer_tiempos(args.vqgan_dir, args.dispositivo, red)
            if datos is None:
                print(f"[AVISO] No hay tiempos de {etiqueta} en {args.vqgan_dir}")
            else:
                series.append((etiqueta, color, datos))

    if args.output is None:
        if len(series) > 1:
            if args.separar_vqgan:
                sufijo = "_sep"
            elif args.vqgan_reduccion:
                sufijo = f"_x{args.vqgan_reduccion}"
            else:
                sufijo = ""
            nombre = f"tiempos_densidad_vqvae_vs_vqgan{sufijo}.pdf"
        else:
            nombre = "tiempos_densidad.pdf"
        args.output = os.path.join(args.dir, nombre)

    # ---------- Figura ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for j, (ax, nom) in enumerate(zip(axes, ["Comprimir", "Descomprimir"])):
        valores = [s[2][j] for s in series]
        lo = min(v.min() for v in valores)
        hi = max(v.max() for v in valores)
        bins = np.logspace(np.log10(lo * 0.95), np.log10(hi * 1.05), args.bins)
        x = np.logspace(np.log10(lo * 0.9), np.log10(hi * 1.1), 3000)

        print(f"\n{nom}:")
        ymax = 0.0
        for (etiqueta, color, datos), v in zip(series, valores):
            mediana, p95 = np.median(v), np.percentile(v, 95)

            # Histograma de densidad: n_j / (n · Δt_j), en 1/ms
            if not args.sin_histograma:
                dens, bordes = np.histogram(v, bins=bins, density=True)
                ax.stairs(dens, bordes, fill=True, alpha=0.25, color=color)
                area_hist = np.sum(dens * np.diff(bordes))
                ymax = max(ymax, dens.max())
            else:
                area_hist = float("nan")

            # KDE gaussiana con ancho de Silverman
            h = ancho_silverman(v)
            f = kde(v, x, h)
            ymax = max(ymax, f.max())
            area_kde = np.trapezoid(f, x)
            ax.plot(x, f, color=color, linewidth=1.5,
                    label=f"{etiqueta} (mediana = {mediana:.2f} ms, p95 = {p95:.2f} ms)")

            ax.axvline(mediana, color=color, linestyle="--", linewidth=1)
            ax.axvline(p95, color=color, linestyle=":", linewidth=1)
            print(f"  {etiqueta:10s}: {len(v)} medidas de {datos[2]} modelos | media {v.mean():.3f} | "
                  f"mediana {mediana:.3f} | p95 {p95:.3f} | máx {v.max():.3f} ms | "
                  f"h = {h * 1000:.1f} µs | área histograma = {area_hist:.3f} | área KDE = {area_kde:.3f}")

        ejes_log(ax)
        if args.logy:
            ax.set_yscale("log")
            ax.set_ylim(1e-3, ymax * 3)
        else:
            ax.set_ylim(0, ymax * 1.1)
        ax.set_title(nom)
        ax.set_xlabel("Tiempo por CSI (ms, escala log.)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Densidad de probabilidad (1/ms)")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"\n--> Guardado en: {args.output}")


if __name__ == "__main__":
    main()