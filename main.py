import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.vqvae import VQVAE
import utils
from config import (
    CAEZ_MODELS_DIR, FRAUNHOFER_MODELS_DIR, GIROS_MODELS_DIR, MMGESTURE_MODELS_DIR, DISCA_MODELS_DIR,
    DISCB_MODELS_DIR,
)
from grid_tensor_fraunhofer_dataset import FRAUNHOFER_TAPS
from grid_tensor_disca_dataset import DISCA_FILAS_REALES
from grid_tensor_discb_dataset import DISCB_FILAS_SIN_CENTRO

parser = argparse.ArgumentParser()

"""
Hyperparameters
"""
timestamp = utils.readable_timestamp()

parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--n_updates", type=int, default=5000)
parser.add_argument("--n_hiddens", type=int, default=128)
parser.add_argument("--n_residual_hiddens", type=int, default=32)
parser.add_argument("--n_residual_layers", type=int, default=2)
parser.add_argument("--embedding_dim", type=int, default=64)
parser.add_argument("--n_embeddings", type=int, default=512)
parser.add_argument("--beta", type=float, default=0.25)
parser.add_argument("--learning_rate", type=float, default=3e-4)
parser.add_argument("--log_interval", type=int, default=50)
parser.add_argument("--dataset", type=str, default="CAEZ",
                    help="CAEZ, FRAUNHOFER, GIROS, FAWN, 5GMMGESTURE, DISCA, DISCB...")
parser.add_argument(
    "--quantizer", type=str, default="original", choices=["original", "ema"],
    help="original: codebook por gradiente | ema: media móvil + reinicio de códigos muertos",
)

# Validación durante el entrenamiento
parser.add_argument("--eval_interval", type=int, default=250,
                    help="Cada cuántas updates se calcula el NMSE de validación")
parser.add_argument("--val_batches", type=int, default=0,
                    help="Lotes de validación en cada evaluación (0 = todos)")
parser.add_argument("--patience", type=int, default=0,
                    help="Parar si el NMSE de validación no mejora en tantas evaluaciones "
                         "seguidas (0 = no parar nunca)")

# Guardado del modelo
parser.add_argument("-save", action="store_true")
parser.add_argument(
    "--filename", type=str, default=None,
    help="Ruta del mejor modelo (.pth). Por defecto: <dataset>/vqvae-models.../nembeddings{K}/model.pth. "
         "El de la última update se guarda en la misma carpeta como model_last.pth",
)

args = parser.parse_args()

# Reducción 2 x 2 (5GmmGesture, DISC-A y DISC-B) o 4 x 1 (resto). Se guarda en los hiperparámetros del
# checkpoint para que compressor.py construya el modelo igual.
args.down2d = utils.get_down2d(args.dataset)

if args.filename is None:
    if "CAEZ" in args.dataset:
        models_dir = CAEZ_MODELS_DIR
    elif "FRAUNHOFER" in args.dataset:
        models_dir = FRAUNHOFER_MODELS_DIR
    elif "GIROS" in args.dataset:
        models_dir = GIROS_MODELS_DIR
    elif "5GMMGESTURE" in args.dataset:
        models_dir = MMGESTURE_MODELS_DIR
    elif "DISCA" in args.dataset:
        models_dir = DISCA_MODELS_DIR
    elif "DISCB" in args.dataset:
        models_dir = DISCB_MODELS_DIR
    else:
        models_dir = None
    if models_dir is not None:
        args.filename = os.path.join(models_dir, f"nembeddings{args.n_embeddings}", "model.pth")
    else:
        args.filename = timestamp


def ruta_ultimo(filename):
    """Ruta del modelo de la última update: model.pth -> model_last.pth (misma carpeta)."""
    base, ext = os.path.splitext(filename)
    return f"{base}_last{ext if ext else '.pth'}"


args.filename_last = ruta_ultimo(args.filename)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if args.save:
    print(f"--> Mejor modelo (validación) se guardará en: {args.filename}")
    print(f"--> Último modelo se guardará en:            {args.filename_last}")

"""
Load data and define batch data loaders
"""
training_data, validation_data, training_loader, validation_loader, x_train_var = (
    utils.load_data_and_data_loaders(args.dataset, args.batch_size)
)

in_channels = utils.get_in_channels(args.dataset)
print(f"--> Dataset: {args.dataset} | Canales de entrada: {in_channels} | "
      f"Reducción: {'2 x 2' if args.down2d else '4 x 1'}")


def filas_nmse(dataset_name):
    """Filas que cuentan en el NMSE de validación (sin el padding / relleno), igual que el compressor."""
    if "DISCA" in dataset_name:
        return DISCA_FILAS_REALES                 # sin las filas 30-34 de relleno
    if "DISCB" in dataset_name:
        return DISCB_FILAS_SIN_CENTRO             # sin la raya de velocidad cero (31-33)
    if "CAEZ" in dataset_name:
        return list(range(273))                   # sin el padding 273 -> 276
    if "FRAUNHOFER" in dataset_name:
        return list(range(FRAUNHOFER_TAPS))       # sin el padding 49 -> 52
    return None                                   # todas


NMSE_ROWS = filas_nmse(args.dataset)

"""
Set up VQ-VAE model
"""
model = VQVAE(
    args.n_hiddens,
    args.n_residual_hiddens,
    args.n_residual_layers,
    args.n_embeddings,
    args.embedding_dim,
    args.beta,
    in_dim=in_channels,
    quantizer=args.quantizer,
    down2d=args.down2d,
).to(device)
print(f"--> Cuantizador: {args.quantizer}")

optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, amsgrad=True)
model.train()

results = {
    "n_updates": 0,
    "recon_errors": [],
    "loss_vals": [],
    "perplexities": [],
    # Validación: update (contando desde 1), NMSE en dB y perplejidad media
    "val_updates": [],
    "val_nmse_db": [],
    "val_perplexities": [],
    "best_update": None,
    "best_val_nmse_db": None,
}


@torch.no_grad()
def evaluate():
    """
    NMSE de validación como en compressor.py: NMSE de cada muestra ||x - x_hat||^2 / ||x||^2
    (solo filas reales), media en LINEAL y paso a dB al final. En modo eval el cuantizador EMA
    no actualiza el diccionario, así que evaluar no cambia el modelo.
    """
    model.eval()
    ratios, perps = [], []
    for b, (x, _) in enumerate(validation_loader):
        if args.val_batches and b >= args.val_batches:
            break
        x = x.to(device)
        _, x_hat, perplexity = model(x)
        if NMSE_ROWS is not None:
            x = x[:, :, NMSE_ROWS, :]
            x_hat = x_hat[:, :, NMSE_ROWS, :]
        mse = torch.sum((x_hat - x) ** 2, dim=(1, 2, 3))
        power = torch.sum(x ** 2, dim=(1, 2, 3))
        keep = power > 0
        ratios.append((mse[keep] / power[keep]).cpu())
        perps.append(perplexity.item())
    model.train()
    nmse_db = 10 * np.log10(torch.cat(ratios).mean().item())
    return nmse_db, float(np.mean(perps))


def guardar(path, extra=None):
    hp = dict(args.__dict__)
    hp["best_update"] = results["best_update"]
    hp["best_val_nmse_db"] = results["best_val_nmse_db"]
    if extra:
        hp.update(extra)
    utils.save_model_and_results(model, results, hp, path)


def train():
    train_iter = iter(training_loader)
    steps_per_epoch = len(training_loader)
    print(f"--> {args.n_updates} updates | {steps_per_epoch} updates por época "
          f"(≈ {args.n_updates / steps_per_epoch:.2f} épocas) | validación cada "
          f"{args.eval_interval} updates")

    best = float("inf")
    sin_mejora = 0

    pbar = tqdm(range(args.n_updates), desc="Entrenando", unit="upd", dynamic_ncols=True)

    for i in pbar:
        try:
            (x, _) = next(train_iter)
        except StopIteration:
            train_iter = iter(training_loader)
            (x, _) = next(train_iter)

        x = x.to(device)
        optimizer.zero_grad()

        embedding_loss, x_hat, perplexity = model(x)
        recon_loss = torch.mean((x_hat - x) ** 2) / x_train_var
        loss = recon_loss + embedding_loss

        loss.backward()
        optimizer.step()

        results["recon_errors"].append(recon_loss.cpu().detach().numpy())
        results["perplexities"].append(perplexity.cpu().detach().numpy())
        results["loss_vals"].append(loss.cpu().detach().numpy())
        results["n_updates"] = i

        if i % 10 == 0:
            pbar.set_postfix(
                epoca=f"{i / steps_per_epoch:.2f}",
                recon=f"{np.mean(results['recon_errors'][-10:]):.4f}",
                perp=f"{np.mean(results['perplexities'][-10:]):.1f}",
                mejor=f"{best:.2f}dB" if best < float("inf") else "-",
            )

        if i % args.log_interval == 0:
            tqdm.write(
                f"Update #{i} ({100 * (i + 1) / args.n_updates:.1f} %) | "
                f"Recon Error: {np.mean(results['recon_errors'][-args.log_interval:]):.5f} | "
                f"Loss: {np.mean(results['loss_vals'][-args.log_interval:]):.5f} | "
                f"Perplexity: {np.mean(results['perplexities'][-args.log_interval:]):.1f}"
            )

        # Validación cada eval_interval updates y siempre en la última
        u = i + 1
        if u % args.eval_interval == 0 or u == args.n_updates:
            nmse_db, val_perp = evaluate()
            results["val_updates"].append(u)
            results["val_nmse_db"].append(nmse_db)
            results["val_perplexities"].append(val_perp)

            if nmse_db < best:
                best = nmse_db
                sin_mejora = 0
                results["best_update"] = u
                results["best_val_nmse_db"] = nmse_db
                if args.save:
                    guardar(args.filename)
                marca = "  <- nuevo mejor"
            else:
                sin_mejora += 1
                marca = ""

            tqdm.write(
                f"[VAL] update {u} | NMSE {nmse_db:.2f} dB | perplejidad {val_perp:.1f} | "
                f"mejor: {best:.2f} dB (update {results['best_update']}){marca}"
            )

            # El último se reescribe en cada evaluación (por si se corta el entrenamiento)
            if args.save:
                guardar(args.filename_last)

            if args.patience and sin_mejora >= args.patience:
                tqdm.write(f"--> Parada: {args.patience} evaluaciones seguidas sin mejorar.")
                break

    pbar.close()

    print(f"\n--> Mejor NMSE de validación: {results['best_val_nmse_db']:.2f} dB "
          f"en la update {results['best_update']} de {results['n_updates'] + 1}")
    if args.save:
        guardar(args.filename_last)
        print(f"--> Mejor modelo:  {args.filename}")
        print(f"--> Último modelo: {args.filename_last}")


if __name__ == "__main__":
    train()