#!/usr/bin/env python3
"""
Curva de entrenamiento a partir de uno o varios checkpoints: error de reconstrucción y
perplejidad frente al número de updates (suavizados con una media móvil) y, si el checkpoint
la tiene, la curva de NMSE de validación con la update del mejor modelo.

Para ver la curva entera usa model_last.pth (el mejor, model.pth, solo tiene la historia
hasta la update en que se guardó).

Uso:
  python curva_entrenamiento.py --model_path <ruta/model_last.pth> [--window 500] [--output curva.pdf]
  python curva_entrenamiento.py --model_path a/model_last.pth b/model_last.pth --labels K=512 K=8
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def media_movil(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def tabla_entrenamiento(rec_s, perp_s, w, n):
    """Error suavizado en distintos puntos y mejora respecto al punto anterior."""
    print(f"\n{'updates':>8} {'recon (media)':>14} {'mejora vs anterior':>19} {'perplejidad':>12}")
    previo = None
    for u in [1000, 2500, 5000, 10000, 15000, 20000, 30000, 40000, 50000]:
        if u > n:
            break
        i = u - w
        if i < 0:
            continue
        r = rec_s[i]
        mejora = f"{100 * (previo - r) / previo:6.1f} %" if previo else ""
        print(f"{u:>8} {r:>14.5f} {mejora:>19} {perp_s[i]:>12.1f}")
        previo = r


def tabla_validacion(vu, vn, vp, tolerancia):
    """NMSE de validación en cada evaluación, el mejor y desde cuándo se está cerca de él."""
    vu, vn, vp = np.asarray(vu), np.asarray(vn), np.asarray(vp)
    best_i = int(np.argmin(vn))
    print(f"\n{'update':>8} {'NMSE val (dB)':>14} {'perplejidad':>12}")
    paso = max(1, len(vu) // 20)       # como mucho unas 20 filas
    for j in range(len(vu)):
        if j % paso == 0 or j == best_i or j == len(vu) - 1:
            marca = "  <- mejor" if j == best_i else ""
            print(f"{vu[j]:>8} {vn[j]:>14.2f} {vp[j]:>12.1f}{marca}")
    # Primera update a partir de la cual el NMSE ya no se aleja más de 'tolerancia' dB del mejor
    dentro = vn <= vn[best_i] + tolerancia
    estable = None
    for j in range(len(vn)):
        if dentro[j:].all():
            estable = vu[j]
            break
    print(f"\nMejor NMSE de validación: {vn[best_i]:.2f} dB en la update {vu[best_i]}")
    print(f"Último NMSE de validación: {vn[-1]:.2f} dB (update {vu[-1]}), "
          f"{vn[-1] - vn[best_i]:+.2f} dB respecto al mejor")
    if estable is not None:
        print(f"Desde la update {estable} siempre a menos de {tolerancia} dB del mejor")
    else:
        print(f"Al final sigue a más de {tolerancia} dB del mejor (prueba con --tolerancia mayor)")
    return vu[best_i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, nargs="+",
                   help="Uno o varios checkpoints (mejor model_last.pth)")
    p.add_argument("--labels", nargs="+", default=None, help="Nombre de cada curva en la leyenda")
    p.add_argument("--window", type=int, default=500, help="Ventana de la media móvil (updates)")
    p.add_argument("--marca", type=int, default=5000,
                   help="Línea vertical de referencia (0 = ninguna)")
    p.add_argument("--tolerancia", type=float, default=0.2,
                   help="dB respecto al mejor NMSE de validación para considerar que ya está estable")
    p.add_argument("--output", default="curva_entrenamiento.pdf")
    args = p.parse_args()

    labels = args.labels or [os.path.basename(os.path.dirname(m)) or m for m in args.model_path]
    if len(labels) != len(args.model_path):
        raise SystemExit("--labels tiene que tener tantos nombres como --model_path")

    datos = []
    for path, label in zip(args.model_path, labels):
        c = torch.load(path, map_location="cpu", weights_only=False)
        r = c["results"]
        rec = np.array(r["recon_errors"], dtype=float)
        perp = np.array(r["perplexities"], dtype=float)
        n = len(rec)
        w = min(args.window, n)
        rec_s, perp_s = media_movil(rec, w), media_movil(perp, w)
        x = np.arange(w, n + 1)  # el valor suavizado i corresponde al update w+i

        print(f"\n===== {label} ({path}) =====")
        print(f"Updates guardados: {n}")
        tabla_entrenamiento(rec_s, perp_s, w, n)

        val = None
        vu, vn, vp = r.get("val_updates"), r.get("val_nmse_db"), r.get("val_perplexities")
        if not vu and vn and isinstance(vn[0], (tuple, list)):
            # Formato del VQGAN: val_nmse_db = [(update, dB), ...] y sin perplejidad de validación
            vu = [u for u, _ in vn]
            vn = [d for _, d in vn]
            vp = [float("nan")] * len(vn)
        if vu:
            best_u = tabla_validacion(vu, vn, vp, args.tolerancia)
            val = (vu, vn, best_u)
        datos.append((label, x, rec_s, perp_s, val))

    hay_val = any(d[4] is not None for d in datos)
    n_paneles = 3 if hay_val else 2
    fig, axes = plt.subplots(n_paneles, 1, figsize=(8, 2.8 * n_paneles), sharex=True,
                             constrained_layout=True)
    a1, a2 = axes[0], axes[1]

    for k, (label, x, rec_s, perp_s, val) in enumerate(datos):
        color = f"C{k}"
        a1.plot(x, rec_s, color=color, label=label)
        a2.plot(x, perp_s, color=color, label=label)
        if val is not None:
            vu, vn, best_u = val
            a3 = axes[2]
            a3.plot(vu, vn, color=color, marker=".", markersize=3, label=label)
            a3.axvline(best_u, color=color, linestyle=":", linewidth=1)
            a3.plot([best_u], [min(vn)], marker="*", color=color, markersize=10)

    a1.set_yscale("log")
    a1.set_ylabel("Error de reconstrucción\n(MSE / varianza)")
    a2.set_ylabel("Perplejidad")
    if hay_val:
        axes[2].set_ylabel("NMSE de validación (dB)")
        axes[2].text(0.99, 0.95, "★ = mejor modelo (model.pth)", transform=axes[2].transAxes,
                     ha="right", va="top", fontsize=8, color="gray")
    axes[-1].set_xlabel("Updates")
    for a in axes:
        a.grid(alpha=0.3)
        if args.marca:
            a.axvline(args.marca, color="gray", linestyle="--", linewidth=1)
    if args.marca:
        a1.text(args.marca, a1.get_ylim()[1], f" {args.marca:,}".replace(",", "."),
                va="top", fontsize=8, color="gray")
    if len(datos) > 1:
        a1.legend(fontsize=8)

    fig.savefig(args.output, bbox_inches="tight")
    print(f"\n--> Guardado en: {args.output}")


if __name__ == "__main__":
    main()