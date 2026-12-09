#!/usr/bin/env python3
"""
Tiempos de compresión y descompresión del VQ-VAE, CSI a CSI (lote de 1).
Misma metodología y mismo formato que tiempos_vqgan_v2.py, para comparar los dos modelos.

  Comprimir    = encoder -> pre_quantization_conv -> cuantizador (grid con padding -> índices)
  Descomprimir = decoder, desde el latente cuantizado z_q (calculado fuera del cronómetro)

Uso:
  python tiempos_vqvae.py --dataset FAWN --n_embeddings 512
  python tiempos_vqvae.py --dataset FAWN --n_embeddings 512 --device cpu --n 20
"""

import argparse
import csv
import glob
import math
import os
import time

import numpy as np
import torch

from config import DATA_BASE_DIR
from models.vqvae import VQVAE
from compressor import DATASETS, prepare_input
from grid_tensor_caez_dataset import list_caez_grid_files, load_grid
from grid_tensor_fraunhofer_dataset import list_fraunhofer_files, load_fraunhofer
from grid_tensor_giros_dataset import list_giros_files, load_giros
from grid_tensor_5gmmgesture_dataset import MMGestureTensorDataset

# Carpeta de cada dataset dentro de <DATA_BASE_DIR>/datasets
CARPETAS = {
    "FAWN": "medidas-fawn/3gpp",
    "GIROS": "GIROS/dataset_12-03",
    "CAEZ": "caez/caez_5g_outdoor",
    "FRAUNHOFER": "fraunhofer5G",
    "5GMMGESTURE": "5GmmGesture",
}
REDUCCION = 4   # factor total del VQ-VAE (4 x 1, o 2 x 2 en 5GmmGesture)

CABECERA_RESUMEN = [
    "dataset", "reduccion", "K", "dispositivo", "n", "bytes_csi",
    "comp_media_ms", "comp_desv_ms", "comp_mediana_ms", "comp_p5_ms", "comp_p95_ms",
    "comp_min_ms", "comp_max_ms",
    "desc_media_ms", "desc_desv_ms", "desc_mediana_ms", "desc_p5_ms", "desc_p95_ms",
    "desc_min_ms", "desc_max_ms",
]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def stats(v):
    v = np.asarray(v)
    return dict(media=v.mean(), desv=v.std(), mediana=np.median(v),
                p5=np.percentile(v, 5), p95=np.percentile(v, 95), min=v.min(), max=v.max())


def listar(dataset, input_dir):
    """Misma lista y mismo orden que en el entrenamiento y en compressor.py."""
    if dataset == "CAEZ":
        return list_caez_grid_files(input_dir), load_grid
    if dataset == "FRAUNHOFER":
        return list_fraunhofer_files(input_dir), load_fraunhofer
    if dataset == "GIROS":
        return list_giros_files(input_dir), load_giros
    if dataset == "5GMMGESTURE":
        return list(MMGestureTensorDataset(input_dir).tensor_files), load_grid
    return sorted(glob.glob(os.path.join(input_dir, "*.pt"))), load_grid   # FAWN


def csi_de_test(files, n, seed=42):
    """Los n primeros CSI del test (split 80/10/10 con la misma semilla que el entrenamiento)."""
    _, _, test = torch.utils.data.random_split(
        range(len(files)), [0.8, 0.1, 0.1], generator=torch.Generator().manual_seed(seed))
    idx = sorted(test.indices)[:n]
    return [files[i] for i in idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=DATASETS.keys())
    p.add_argument("--n_embeddings", type=int, required=True)
    p.add_argument("--model_path", default=None,
                   help="Por defecto: <dataset>/vqvae-models-ema/nembeddings{K}/model.pth")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   choices=["cuda", "cpu"])
    p.add_argument("--n", type=int, default=100, help="Número de CSI del test")
    p.add_argument("--warmup", type=int, default=20, help="Pasadas de calentamiento")
    p.add_argument("--no_benchmark", action="store_true", help="Desactiva cudnn.benchmark")
    p.add_argument("--out_dir", default="tiempos_vqvae")
    p.add_argument("--resumen", default=None,
                   help="Por defecto: <out_dir>/resumen_tiempos_vqvae.csv")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = not args.no_benchmark
    cfg = DATASETS[args.dataset]
    K = args.n_embeddings

    if args.model_path is None:
        args.model_path = os.path.join(DATA_BASE_DIR, "datasets", CARPETAS[args.dataset],
                                       "vqvae-models-ema", f"nembeddings{K}", "model.pth")
    if args.resumen is None:
        args.resumen = os.path.join(args.out_dir, "resumen_tiempos_vqvae.csv")
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- Modelo ----------
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    hp = ckpt.get("hyperparameters", {})
    down2d = hp.get("down2d", False)
    model = VQVAE(
        hp.get("n_hiddens", 128), hp.get("n_residual_hiddens", 32), hp.get("n_residual_layers", 2),
        hp.get("n_embeddings", K), hp.get("embedding_dim", 64), hp.get("beta", 0.25),
        in_dim=cfg["in_dim"], quantizer=hp.get("quantizer", "original"), down2d=down2d,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    n_param = sum(p.numel() for p in model.parameters()) + \
        sum(b.numel() for b in model.vector_quantization.buffers())
    print(f"--> Modelo: {args.model_path}")
    print(f"--> {args.dataset} | K={K} | cuantizador={hp.get('quantizer', 'original')} | "
          f"reducción={'2 x 2' if down2d else '4 x 1'} | {n_param / 1e6:.2f} M parámetros | "
          f"dispositivo={device} | cudnn.benchmark={torch.backends.cudnn.benchmark}")

    # ---------- CSI del test ----------
    files, load = listar(args.dataset, cfg["input_dir"])
    elegidos = csi_de_test(files, args.n)
    grids = [prepare_input(load(f, torch.float32), cfg)[0].to(device) for f in elegidos]
    n = len(grids)
    print(f"--> {n} CSI del test, forma de entrada {tuple(grids[0].shape)}")

    def comprimir(x):
        z = model.pre_quantization_conv(model.encoder(x))
        _, _, _, _, idx = model.vector_quantization(z)
        return idx

    def latente(x):
        z = model.pre_quantization_conv(model.encoder(x))
        _, z_q, _, _, _ = model.vector_quantization(z)
        return z_q

    with torch.inference_mode():
        # Tokens por CSI y tamaño comprimido
        z0 = model.pre_quantization_conv(model.encoder(grids[0]))
        tokens = z0.shape[-2] * z0.shape[-1]
        bytes_csi = tokens * math.log2(K) / 8
        print(f"--> Latente {z0.shape[-2]} x {z0.shape[-1]} = {tokens} tokens | "
              f"{bytes_csi:.1f} bytes por CSI")

        # Calentamiento con CSI reales
        for i in range(args.warmup):
            model.decoder(latente(grids[i % n]))
        sync(device)

        # Medida, CSI a CSI
        t_comp, t_desc = [], []
        for x in grids:
            sync(device)
            t0 = time.perf_counter()
            comprimir(x)
            sync(device)
            t_comp.append((time.perf_counter() - t0) * 1000)

            z_q = latente(x)                      # fuera del cronómetro
            sync(device)
            t0 = time.perf_counter()
            model.decoder(z_q)
            sync(device)
            t_desc.append((time.perf_counter() - t0) * 1000)

    # ---------- CSV de los tiempos ----------
    nombre = f"tiempos_{args.dataset}_x{REDUCCION}_K{K}_{args.device}.csv"
    ruta = os.path.join(args.out_dir, nombre)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["csi", "comprimir_ms", "descomprimir_ms"])
        for f_csi, tc, td in zip(elegidos, t_comp, t_desc):
            w.writerow([os.path.splitext(os.path.basename(f_csi))[0], f"{tc:.4f}", f"{td:.4f}"])

    # ---------- Resumen ----------
    sc, sd = stats(t_comp), stats(t_desc)
    fila = [args.dataset, REDUCCION, K, args.device, n, f"{bytes_csi:.1f}"]
    fila += [f"{sc[k]:.4f}" for k in ("media", "desv", "mediana", "p5", "p95", "min", "max")]
    fila += [f"{sd[k]:.4f}" for k in ("media", "desv", "mediana", "p5", "p95", "min", "max")]
    nuevo = not os.path.isfile(args.resumen)
    with open(args.resumen, "a", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(CABECERA_RESUMEN)
        w.writerow(fila)

    # ---------- Pantalla ----------
    for nom, s in (("Comprimir   ", sc), ("Descomprimir", sd)):
        print(f"{nom}: {s['media']:.3f} ± {s['desv']:.3f} ms | mediana {s['mediana']:.3f} | "
              f"p5 {s['p5']:.3f} | p95 {s['p95']:.3f} | min {s['min']:.3f} | max {s['max']:.3f}")
    print(f"--> Tiempos en: {ruta}")
    print(f"--> Resumen en: {args.resumen}")


if __name__ == "__main__":
    main()