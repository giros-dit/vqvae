import argparse
import glob
import os
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from config import (
    FAWN_ROOT_DIR, FAWN_MODELS_DIR, FAWN_RECON_DIR,
    CAEZ_ROOT_DIR, CAEZ_MODELS_DIR, CAEZ_RECON_DIR,
    FRAUNHOFER_ROOT_DIR, FRAUNHOFER_MODELS_DIR, FRAUNHOFER_RECON_DIR,
    GIROS_ROOT_DIR, GIROS_MODELS_DIR, GIROS_RECON_DIR,
    MMGESTURE_ROOT_DIR, MMGESTURE_MODELS_DIR, MMGESTURE_RECON_DIR,
    DISCA_ROOT_DIR, DISCA_MODELS_DIR, DISCA_RECON_DIR,
    DISCB_ROOT_DIR, DISCB_MODELS_DIR, DISCB_RECON_DIR,
    DISCBM_ROOT_DIR, DISCBM_MODELS_DIR, DISCBM_RECON_DIR,
)
from models.vqvae import VQVAE
from grid_tensor_caez_dataset import (
    load_grid, list_caez_grid_files,
    CAEZ_CHANNELS, CAEZ_SUBCARRIERS, CAEZ_PADDED_SUBCARRIERS, CAEZ_SYMBOLS,
)
from grid_tensor_fraunhofer_dataset import (
    list_fraunhofer_files, load_fraunhofer,
    FRAUNHOFER_CHANNELS, FRAUNHOFER_TAPS, FRAUNHOFER_PADDED_TAPS, FRAUNHOFER_ANCHORS,
)
from grid_tensor_giros_dataset import (
    list_giros_files, load_giros,
    GIROS_CHANNELS, GIROS_SUBCARRIERS, GIROS_SYMBOLS,
)
from grid_tensor_disca_dataset import (
    list_disca_files, load_disca,
    DISCA_CHANNELS, DISCA_VELOCIDADES, DISCA_INSTANTES, DISCA_FILAS_REALES,
)
from grid_tensor_discb_dataset import (
    list_discb_files, load_discb,
    DISCB_CHANNELS, DISCB_VELOCIDADES, DISCB_INSTANTES,
    DISCB_FILAS_SIN_CENTRO, DISCB_FILAS_TODAS, DISCBM_SPLIT_CSV,
)
from grid_tensor_5gmmgesture_dataset import MMGestureTensorDataset

# Configuración por dataset.
#   models_dir -> el modelo de K embeddings está en models_dir/nembeddings{K}/model.pth
#   recon_dir  -> las reconstrucciones van a recon_dir/torch.float8_e4m3fn_{K}/
#   height     -> filas reales; padded_height -> filas tras el padding; width -> columnas
#   down2d     -> True si el modelo reduce 2 x 2 (5GmmGesture, DISC-A, DISC-B)
#   rows       -> (opcional) filas que cuentan en el NMSE principal
#   rows_alt   -> (opcional) filas de una segunda medida del NMSE (DISC-B: las 64)
DATASETS = {
    "FAWN": dict(input_dir=FAWN_ROOT_DIR, models_dir=FAWN_MODELS_DIR, recon_dir=FAWN_RECON_DIR,
                 in_dim=2, height=360, padded_height=360, width=6, down2d=False),
    "CAEZ": dict(input_dir=CAEZ_ROOT_DIR, models_dir=CAEZ_MODELS_DIR, recon_dir=CAEZ_RECON_DIR,
                 in_dim=CAEZ_CHANNELS, height=CAEZ_SUBCARRIERS,
                 padded_height=CAEZ_PADDED_SUBCARRIERS, width=CAEZ_SYMBOLS, down2d=False),
    "FRAUNHOFER": dict(input_dir=FRAUNHOFER_ROOT_DIR, models_dir=FRAUNHOFER_MODELS_DIR,
                       recon_dir=FRAUNHOFER_RECON_DIR,
                       in_dim=FRAUNHOFER_CHANNELS, height=FRAUNHOFER_TAPS,
                       padded_height=FRAUNHOFER_PADDED_TAPS, width=FRAUNHOFER_ANCHORS,
                       down2d=False),
    "GIROS": dict(input_dir=GIROS_ROOT_DIR, models_dir=GIROS_MODELS_DIR, recon_dir=GIROS_RECON_DIR,
                  in_dim=GIROS_CHANNELS, height=GIROS_SUBCARRIERS,
                  padded_height=GIROS_SUBCARRIERS, width=GIROS_SYMBOLS, down2d=False),
    "5GMMGESTURE": dict(input_dir=MMGESTURE_ROOT_DIR, models_dir=MMGESTURE_MODELS_DIR,
                        recon_dir=MMGESTURE_RECON_DIR,
                        in_dim=1, height=50, padded_height=50, width=56, down2d=True),
    "DISCA": dict(input_dir=DISCA_ROOT_DIR, models_dir=DISCA_MODELS_DIR, recon_dir=DISCA_RECON_DIR,
                  in_dim=DISCA_CHANNELS, height=DISCA_VELOCIDADES,
                  padded_height=DISCA_VELOCIDADES, width=DISCA_INSTANTES, down2d=True,
                  rows=DISCA_FILAS_REALES),
    # DISC-B: NMSE principal sin la raya de velocidad cero (filas 31-33) y, además,
    # NMSE con las 64 filas (rows_alt)
    "DISCB": dict(input_dir=DISCB_ROOT_DIR, models_dir=DISCB_MODELS_DIR, recon_dir=DISCB_RECON_DIR,
                  in_dim=DISCB_CHANNELS, height=DISCB_VELOCIDADES,
                  padded_height=DISCB_VELOCIDADES, width=DISCB_INSTANTES, down2d=True,
                  rows=DISCB_FILAS_SIN_CENTRO, rows_alt=DISCB_FILAS_TODAS,
                  rows_label="sin la raya central (filas 31-33)",
                  rows_alt_label="con las 64 filas"),
    # DISC-B MULTIPLE (ancho 61 rellenado a 64): las filas 31-33 son ceros de relleno, así
    # que solo hay un NMSE, sin ellas (mismas filas que el NMSE principal de SINGLE).
    # Por defecto usa los modelos de SINGLE y todos los trozos son de test.
    "DISCBM": dict(input_dir=DISCBM_ROOT_DIR, models_dir=DISCBM_MODELS_DIR,
                   recon_dir=DISCBM_RECON_DIR,
                   in_dim=DISCB_CHANNELS, height=DISCB_VELOCIDADES,
                   padded_height=DISCB_VELOCIDADES, width=DISCB_INSTANTES, down2d=True,
                   rows=DISCB_FILAS_SIN_CENTRO),
}


def parse_args():
  parser = argparse.ArgumentParser(
      description="Compresión y descompresión VQ-VAE con soporte float8"
  )
  parser.add_argument("--dataset", type=str, default="CAEZ", choices=DATASETS.keys())
  parser.add_argument(
      "--n_embeddings", type=int, default=512,
      help="Solo se usa para construir las rutas por defecto (nembeddings{K}, _{K})",
  )
  parser.add_argument("--model_path", type=str, default=None,
                      help="Ruta al .pth (por defecto: <models_dir>/nembeddings{K}/model.pth)")
  parser.add_argument("--input_dir", type=str, default=None,
                      help="Tensores originales (por defecto: los de config.py)")
  parser.add_argument("--output_dir", type=str, default=None,
                      help="Destino (por defecto: <recon_dir>/torch.float8_e4m3fn_{K})")
  parser.add_argument("--only_test", action="store_true",
                      help="Procesar solo el test split (el NMSE de test sale igual)")
  parser.add_argument("--extra_grids", type=str, nargs="*", default=[],
                      help="Con --only_test: nombres (sin .pt) que se procesan aunque no sean de test")
  args = parser.parse_args()

  cfg = DATASETS[args.dataset]
  k = args.n_embeddings
  if args.model_path is None:
    args.model_path = os.path.join(cfg["models_dir"], f"nembeddings{k}", "model.pth")
  if args.input_dir is None:
    args.input_dir = cfg["input_dir"]
  if args.output_dir is None:
    args.output_dir = os.path.join(cfg["recon_dir"], f"torch.float8_e4m3fn_{k}")
  return args


def prepare_input(tensor, cfg):
  """(C,H,W) o (H,W) en float8 -> (1, C, padded_H, W) en float32 + ancho original."""
  x = tensor.to(torch.float32)
  if x.ndim == 2:
    x = x.unsqueeze(0)
  x = x[:, :cfg["height"], :]
  x = x.unsqueeze(0)

  w_orig = x.shape[-1]
  if w_orig < cfg["width"]:
    diff = cfg["width"] - w_orig
    x = F.pad(x, (diff // 2, diff - diff // 2, 0, 0), mode="replicate")
  elif w_orig > cfg["width"]:
    x = x[..., :cfg["width"]]
    w_orig = cfg["width"]

  pad_h = cfg["padded_height"] - x.shape[-2]
  if pad_h > 0:
    x = F.pad(x, (0, 0, 0, pad_h), mode="constant", value=0.0)
  return x, w_orig


def test_split_files(files, seed=42):
  """Reproduce el 10% de test de random_split([0.8, 0.1, 0.1]) con la misma semilla."""
  _, _, test_idx = torch.utils.data.random_split(
      range(len(files)), [0.8, 0.1, 0.1],
      generator=torch.Generator().manual_seed(seed),
  )
  return {files[i] for i in test_idx}


def nmse_ratio(orig, recon):
  mse = torch.sum((orig - recon) ** 2).item()
  power = torch.sum(orig ** 2).item()
  if power <= 0:
    return None
  return mse / power


def main():
  args = parse_args()
  cfg = DATASETS[args.dataset]

  os.makedirs(args.output_dir, exist_ok=True)

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"--> Dispositivo: {device}")
  print(f"--> Dataset: {args.dataset}")
  print(f"--> Modelo: {args.model_path}")
  print(f"--> Entrada: {args.input_dir}")
  print(f"--> Salida: {args.output_dir}")

  if not os.path.isfile(args.model_path):
    raise FileNotFoundError(f"No se encontró el modelo en: {args.model_path}")

  checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
  hp = checkpoint.get("hyperparameters", {})

  if "dataset" in hp and args.dataset not in hp["dataset"]:
    print(f"[AVISO] El modelo se entrenó con dataset={hp['dataset']} y estás usando {args.dataset}")

  # Modelos antiguos no guardaban down2d -> eran 4 x 1
  down2d = hp.get("down2d", False)
  if down2d != cfg["down2d"]:
    print(f"[AVISO] El checkpoint tiene down2d={down2d} y el dataset espera {cfg['down2d']}")

  model = VQVAE(
      hp.get("n_hiddens", 128),
      hp.get("n_residual_hiddens", 32),
      hp.get("n_residual_layers", 2),
      hp.get("n_embeddings", 512),
      hp.get("embedding_dim", 64),
      hp.get("beta", 0.25),
      in_dim=cfg["in_dim"],
      quantizer=hp.get("quantizer", "original"),
      down2d=down2d,
  ).to(device)

  model.load_state_dict(checkpoint["model"])
  model.eval()
  print(f"[OK] Modelo cargado (n_embeddings={hp.get('n_embeddings', 512)}, "
        f"cuantizador={hp.get('quantizer', 'original')}, "
        f"reducción={'2 x 2' if down2d else '4 x 1'}).")

  # Misma lista y mismo orden que en el entrenamiento -> mismo split
  if args.dataset == "CAEZ":
    files = list_caez_grid_files(args.input_dir, verbose=True)
    load = load_grid
  elif args.dataset == "FRAUNHOFER":
    files = list_fraunhofer_files(args.input_dir, verbose=True)
    load = load_fraunhofer
  elif args.dataset == "GIROS":
    files = list_giros_files(args.input_dir, verbose=True)
    load = load_giros
  elif args.dataset == "5GMMGESTURE":
    files = list(MMGestureTensorDataset(args.input_dir).tensor_files)
    load = load_grid
  elif args.dataset == "DISCA":
    files, filas_csv = list_disca_files(args.input_dir, verbose=True)
    load = load_disca
  elif args.dataset == "DISCB":
    files, filas_csv = list_discb_files(args.input_dir, verbose=True)
    load = load_discb
  elif args.dataset == "DISCBM":
    files, filas_csv = list_discb_files(args.input_dir, verbose=True, csv_nombre=DISCBM_SPLIT_CSV)
    load = load_discb
  else:
    files = sorted(glob.glob(os.path.join(args.input_dir, "*.pt")))
    load = load_grid
  if len(files) == 0:
    raise RuntimeError(f"No se encontraron archivos .pt en el directorio: {args.input_dir}")

  # Mismo split que en utils.load_data_and_data_loaders
  info_csv = {}
  if args.dataset in ("DISCA", "DISCB", "DISCBM"):
    # DISC-A y DISC-B: el test sale del CSV del reparto (por grabación o por experimento)
    test_files = {f for f, r in zip(files, filas_csv) if r["split"] == "test"}
    info_csv = dict(zip(files, filas_csv))      # para el NMSE por actividad y por equipo
  else:
    # Resto: random_split con semilla 42
    test_files = test_split_files(files)

  if args.only_test:
    extras = set(args.extra_grids)
    to_process = [f for f in files
                  if f in test_files or os.path.splitext(os.path.basename(f))[0] in extras]
    print(f"--> Solo test split: {len(to_process)} de {len(files)} tensores "
          f"({len(test_files)} de test + {len(to_process) - len(test_files)} extra)")
  else:
    to_process = files
    print(f"--> Procesando {len(files)} tensores ({len(test_files)} del test split)...")

  nmse_all, nmse_test = [], []
  nmse_all_alt, nmse_test_alt = [], []      # segunda medida (solo si el dataset tiene rows_alt)
  nmse_grupo = {}                           # (columna del CSV, valor) -> NMSE de test

  with torch.no_grad():
    pbar = tqdm(to_process, desc="Comprimiendo", unit="grid", dynamic_ncols=True)
    for idx, f in enumerate(pbar):
      tensor = load(f, torch.float32)
      orig_ndim = tensor.ndim

      x_in, w_orig = prepare_input(tensor, cfg)
      _, x_hat, _ = model(x_in.to(device))

      # Quitar el padding: filas reales y ancho original
      x_hat = x_hat[..., :cfg["height"], :]
      if w_orig < cfg["width"]:
        diff = cfg["width"] - w_orig
        left = diff // 2
        x_hat = x_hat[..., left:left + w_orig]

      # Clamping para evitar overflow en el rango dinámico de float8_e4m3fn
      x_clamped = torch.clamp(x_hat.squeeze(0), min=-448.0, max=448.0)
      out_tensor = x_clamped.to(torch.float8_e4m3fn).cpu()
      if orig_ndim == 2:
        out_tensor = out_tensor.squeeze(0)

      torch.save(out_tensor, os.path.join(args.output_dir, os.path.basename(f)))

      # NMSE sobre lo que realmente se guarda (incluye el error de float8)
      orig_crop = tensor.to(torch.float32)
      if orig_crop.ndim == 2:
        orig_crop = orig_crop.unsqueeze(0)
      orig_crop = orig_crop[:, :cfg["height"], :w_orig]
      recon = out_tensor.to(torch.float32)
      if recon.ndim == 2:
        recon = recon.unsqueeze(0)
      if "rows_alt" in cfg:
        # Segunda medida (en DISC-B, con las 64 filas)
        ratio_alt = nmse_ratio(orig_crop[:, cfg["rows_alt"], :], recon[:, cfg["rows_alt"], :])
        if ratio_alt is not None:
          nmse_all_alt.append(ratio_alt)
          if f in test_files:
            nmse_test_alt.append(ratio_alt)
      if "rows" in cfg:
        # Solo las filas que cuentan (DISC-A: sin el relleno; DISC-B: sin la raya central)
        orig_crop = orig_crop[:, cfg["rows"], :]
        recon = recon[:, cfg["rows"], :]
      ratio = nmse_ratio(orig_crop, recon)
      if ratio is not None:
        nmse_all.append(ratio)
        if f in test_files:
          nmse_test.append(ratio)
          for col in ("actividad", "equipo"):
            if f in info_csv and col in info_csv[f]:
              nmse_grupo.setdefault((col, info_csv[f][col]), []).append(ratio)

      if (idx + 1) % 500 == 0 and nmse_all:
        pbar.set_postfix(nmse_dB=f"{10 * np.log10(np.mean(nmse_all)):.2f}")

  def to_db(values):
    return 10 * np.log10(np.mean(values)) if values else float("nan")

  print(f"\n[ÉXITO] Grids guardados en:\n{args.output_dir}")
  if not args.only_test:
    print(f"\nNMSE medio (todos los grids): {to_db(nmse_all):.2f} dB")
  print(f"NMSE medio (solo test split):  {to_db(nmse_test):.2f} dB  <- este es el de la curva")
  if "rows_alt" in cfg:
    print(f"  (el NMSE de arriba es {cfg['rows_label']})")
    if not args.only_test:
      print(f"NMSE medio (todos los grids), {cfg['rows_alt_label']}: {to_db(nmse_all_alt):.2f} dB")
    print(f"NMSE medio (solo test split), {cfg['rows_alt_label']}:  {to_db(nmse_test_alt):.2f} dB")
  print(f"Grids de test con NMSE: {len(nmse_test)}")
  if nmse_grupo:
    # Solo DISC: NMSE de test (filas principales) por actividad y, si existe, por equipo
    for col in ("actividad", "equipo"):
      claves = sorted(v for c, v in nmse_grupo if c == col)
      if claves:
        print(f"NMSE de test por {col}: " + " | ".join(
            f"{v} {to_db(nmse_grupo[(col, v)]):.2f} dB ({len(nmse_grupo[(col, v)])})"
            for v in claves))


if __name__ == "__main__":
  main()