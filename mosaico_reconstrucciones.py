#!/usr/bin/env python3
"""
Mosaico de reconstrucciones: la muestra original y sus reconstrucciones con varios K,
para un dataset y un cuantizador, con la misma escala de colores en todos los paneles.

Uso:
  python mosaico_reconstrucciones.py --dataset FAWN --quantizer ema --grid_name <nombre>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import DATA_BASE_DIR

D = os.path.join(DATA_BASE_DIR, "datasets")

# Ejes físicos de DISC-A: columna cada 32 paquetes de 0,27 ms; fila i = velocidad (i - 32) * DV
DISCA_DT = 32 * 2.7e-4                          # s entre columnas (8,64 ms)
DISCA_DV = (3e8 / 60e9) / (2 * 64 * 2.7e-4)     # m/s entre filas (0,145)
DISCA_EXTENT = [0, 64 * DISCA_DT, -32.5 * DISCA_DV, 31.5 * DISCA_DV]
DISCA_FILAS_REALES = [i for i in range(64) if i not in range(30, 35)]

# DISC-B: columna cada ~8,9 ms (medido con la CIR); paquete cada 8,9/32 ms
DISCB_DT = 8.9e-3
DISCB_DV = (3e8 / 60e9) / (2 * 64 * (DISCB_DT / 32))
DISCB_EXTENT = [0, 64 * DISCB_DT, -32.5 * DISCB_DV, 31.5 * DISCB_DV]
DISCB_FILAS_SIN_CENTRO = [i for i in range(64) if i not in (31, 32, 33)]

# db=True: se dibuja 10*log10(valor) (para datos de potencia muy picudos)
DATASETS = {
    "FAWN": dict(
        orig=os.path.join(D, "medidas-fawn/3gpp/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "medidas-fawn/3gpp/vqvaed_{q}"),
        ylabel="Subportadora", xlabel="Símbolo OFDM"),
    "GIROS": dict(
        orig=os.path.join(D, "GIROS/dataset_12-03/tensored_grid/torch.float32"),
        recon=os.path.join(D, "GIROS/dataset_12-03/vqvaed_{q}"),
        ylabel="Subportadora", xlabel="Símbolo OFDM"),
    "CAEZ": dict(
        orig=os.path.join(D, "caez/caez_5g_outdoor/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "caez/caez_5g_outdoor/vqvaed_{q}"),
        ylabel="Frecuencia", xlabel="Símbolo"),
    "FRAUNHOFER": dict(
        orig=os.path.join(D, "fraunhofer5G/preprocessed_test_tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "fraunhofer5G/vqvaed_{q}"),
        ylabel="Retardo (muestra de la CIR)", xlabel="Estación base"),
    "5GMMGESTURE": dict(
        orig=os.path.join(D, "5GmmGesture/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "5GmmGesture/vqvaed_{q}"),
        ylabel="Haz Tx", xlabel="Haz Rx", db=True, fig_h=3.4,
        cbar="Potencia (dB)"),

    # DISC-A: espectrograma micro-Doppler. Velocidad abajo-arriba (origin="lower") en m/s,
    # tiempo en s. El NMSE solo cuenta las 59 filas reales (rows), como en el compressor.
    "DISCA": dict(
        orig=os.path.join(D, "DISC/disc_a/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "DISC/disc_a/vqvaed_{q}"),
        ylabel="Velocidad (m/s)", xlabel="Tiempo (s)", fig_h=3.4,
        cbar="Valor normalizado", origin="lower", extent=DISCA_EXTENT,
        rows=DISCA_FILAS_REALES),

    # DISC-B (solo SINGLE): igual que DISC-A. El NMSE de cada panel no cuenta la raya de
    # velocidad cero (filas 31-33), como el NMSE principal del compressor.
    "DISCB": dict(
        orig=os.path.join(D, "DISC/disc_b/single/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "DISC/disc_b/single/vqvaed_{q}"),
        ylabel="Velocidad (m/s)", xlabel="Tiempo (s)", fig_h=3.4,
        cbar="Valor normalizado", origin="lower", extent=DISCB_EXTENT,
        rows=DISCB_FILAS_SIN_CENTRO, out_sub="DISCB/single"),

    # DISC-B MULTIPLE (ancho 61 rellenado a 64) reconstruido con los modelos de SINGLE.
    # Las filas 31-33 son relleno: no cuentan en el NMSE y se pintan en gris (gris).
    "DISCBM": dict(
        orig=os.path.join(D, "DISC/disc_b/multiple/tensored/torch.float8_e4m3fn"),
        recon=os.path.join(D, "DISC/disc_b/multiple/vqvaed_modelo_single_{q}"),
        ylabel="Velocidad (m/s)", xlabel="Tiempo (s)", fig_h=3.4,
        cbar="Valor normalizado", origin="lower", extent=DISCB_EXTENT,
        rows=DISCB_FILAS_SIN_CENTRO, gris=[31, 32, 33], out_sub="DISCB/multiple"),
}

DB_FLOOR = 1e-4   # valor mínimo antes de pasar a dB (evita log de 0 o de negativos)


def load_chw(path):
    """Carga un tensor y lo devuelve como (C, H, W) en float32."""
    t = torch.load(path, map_location="cpu", weights_only=False).float()
    if t.ndim == 4:
        t = t.squeeze(0)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    return t


def to_image(t, db=False, gris=None):
    """2 canales (I/Q) -> módulo |I + jQ|; 1 canal -> tal cual. Opcionalmente en dB.
    Las filas de 'gris' (relleno) se ponen a NaN para pintarlas en gris."""
    if t.shape[0] == 2:
        img = torch.sqrt(t[0] ** 2 + t[1] ** 2).numpy()
    else:
        img = t[0].numpy().copy()
    if db:
        img = 10 * np.log10(np.clip(img, DB_FLOOR, None))
    if gris:
        img = img.astype(np.float64)
        img[gris, :] = np.nan
    return img


def nmse_db(orig, recon, rows=None):
    """NMSE en lineal (sobre los tensores, no sobre la imagen) y pasado a dB.
    Con rows solo cuentan esas filas."""
    if rows is not None:
        orig, recon = orig[:, rows, :], recon[:, rows, :]
    mse = torch.mean((orig - recon) ** 2).item()
    power = torch.mean(orig ** 2).item()
    if mse <= 0 or power <= 0:
        return float("nan")
    return 10 * np.log10(mse / power)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=DATASETS.keys())
    p.add_argument("--quantizer", required=True, choices=["original", "ema"])
    p.add_argument("--grid_name", required=True, help="Nombre del fichero sin .pt")
    p.add_argument("--ks", type=int, nargs="+", default=[512, 128, 32, 8, 2])
    p.add_argument("--output", default=None)
    args = p.parse_args()

    cfg = DATASETS[args.dataset]
    db = cfg.get("db", False)
    name = args.grid_name[:-3] if args.grid_name.endswith(".pt") else args.grid_name
    recon_base = cfg["recon"].format(q=args.quantizer)

    orig = load_chw(os.path.join(cfg["orig"], f"{name}.pt"))

    gris = cfg.get("gris")
    panels = [("Original", to_image(orig, db, gris))]
    for k in args.ks:
        f = os.path.join(recon_base, f"torch.float8_e4m3fn_{k}", f"{name}.pt")
        if not os.path.isfile(f):
            print(f"[AVISO] No existe la reconstrucción con K={k}: {f}")
            continue
        recon = load_chw(f)
        h = min(orig.shape[-2], recon.shape[-2])
        w = min(orig.shape[-1], recon.shape[-1])
        o, r = orig[:, :h, :w], recon[:, :h, :w]
        n = nmse_db(o, r, cfg.get("rows"))
        print(f"K={k}: NMSE de esta muestra = {n:.2f} dB")
        panels.append((f"$K = {k}$\n{n:.1f} dB", to_image(r, db, gris)))

    # Escala fija con el rango del original: igual en todos los paneles y en los dos
    # cuantizadores. Lo que se sale del rango se pinta con el color del extremo.
    vmin = np.nanmin(panels[0][1])
    vmax = np.nanmax(panels[0][1])
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(1.9 * len(panels) + 1, cfg.get("fig_h", 4.8)),
                             sharey=True, constrained_layout=True)
    for ax, (title, img) in zip(axes, panels):
        im = ax.imshow(img, aspect="auto", cmap=cmap, interpolation="nearest",
                       vmin=vmin, vmax=vmax, origin=cfg.get("origin", "upper"),
                       extent=cfg.get("extent"))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(cfg["xlabel"], fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(cfg["ylabel"], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.9, label=cfg.get("cbar", "Módulo"), extend="both")

    out = args.output or os.path.join(
        args.quantizer.upper(), cfg.get("out_sub", args.dataset),
        f"mosaico_{args.dataset.lower()}_{args.quantizer}.pdf")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"--> Guardado en: {out}")


if __name__ == "__main__":
    main()