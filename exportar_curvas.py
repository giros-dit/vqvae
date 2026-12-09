#!/usr/bin/env python3
"""
Exporta a CSV la pérdida de cada update para todos los K, a partir de los checkpoints.

Uso:
  python exportar_curvas.py --models_dir <carpeta con nembeddings{K}/model.pth> --output curvas.csv
  python exportar_curvas.py ... --metrica loss       (pérdida total en vez del Recon)

Columnas: update, loss_K2, loss_K4, ..., loss_K512
"""

import argparse
import csv
import os
import torch

METRICAS = {
    "recon": "recon_errors",   # MSE / varianza del train (la de las gráficas)
    "loss": "loss_vals",       # pérdida total: recon + codebook + λ·G
    "perp": "perplexities",
    "d": "d_losses",
    "g": "g_losses",
    "lambda": "lambdas",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models_dir", required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128, 256, 512])
    p.add_argument("--metrica", default="recon", choices=METRICAS.keys())
    p.add_argument("--output", default="curvas.csv")
    args = p.parse_args()

    clave = METRICAS[args.metrica]
    columnas, series = [], []
    for k in args.ks:
        path = os.path.join(args.models_dir, f"nembeddings{k}", "model.pth")
        if not os.path.isfile(path):
            print(f"[AVISO] No existe {path}, se salta K={k}")
            continue
        r = torch.load(path, map_location="cpu", weights_only=False)["results"]
        series.append(r[clave])
        columnas.append(f"loss_K{k}")
        print(f"K={k}: {len(r[clave])} updates")

    n = max(len(s) for s in series)
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["update"] + columnas)
        for i in range(n):
            w.writerow([i + 1] + [f"{s[i]:.6g}" if i < len(s) else "" for s in series])
    print(f"--> {n} filas guardadas en {args.output}")


if __name__ == "__main__":
    main()