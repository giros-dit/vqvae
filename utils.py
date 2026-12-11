import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time
import os
import torch.nn.functional as F
import sys
from config import (
        FAWN_ROOT_DIR, CAEZ_ROOT_DIR, FRAUNHOFER_ROOT_DIR, GIROS_ROOT_DIR, MMGESTURE_ROOT_DIR,DISCA_ROOT_DIR,
        DISCB_ROOT_DIR,
)
from datasets.block import BlockDataset, LatentBlockDataset
import numpy as np
from tqdm import tqdm
# Ruta relativa a este fichero (funciona igual en local y en la GPU)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "isac-sensing-presence-ml"))
try:
    from grid_tensor_dataset import GridTensorDataset  # dataset antiguo de GIROS (con etiquetas)
except ImportError:
    GridTensorDataset = None
from grid_tensor_fawn_dataset import FAWNGridSymbolTensorDataset
from grid_tensor_caez_dataset import CAEZGridTensorDataset
from grid_tensor_fraunhofer_dataset import FraunhoferTensorDataset, FRAUNHOFER_TAPS
from grid_tensor_giros_dataset import GIROSTensorDataset
from grid_tensor_5gmmgesture_dataset import MMGestureTensorDataset
from grid_tensor_disca_dataset import DISCATensorDataset, DISCA_FILAS_REALES
from grid_tensor_discb_dataset import DISCBTensorDataset, DISCB_FILAS_SIN_CENTRO

def get_in_channels(dataset_name):
    """Número de canales de entrada según el dataset."""
    if ("CAEZ" in dataset_name or "FRAUNHOFER" in dataset_name
            or "5GMMGESTURE" in dataset_name or "DISCA" in dataset_name
            or "DISCB" in dataset_name):
        return 1
    if "GIROS" in dataset_name or "FAWN" in dataset_name:
        return 2
    return 3


def get_down2d(dataset_name):
    """True si el encoder debe reducir 2 x 2 (los dos ejes) en lugar de 4 x 1.
    Se usa en los datasets que son imágenes 2D: 5GmmGesture y los espectrogramas de DISC-A y DISC-B."""
    return "5GMMGESTURE" in dataset_name or "DISCA" in dataset_name or "DISCB" in dataset_name


def load_cifar():
    train = datasets.CIFAR10(root="data", train=True, download=True,
                             transform=transforms.Compose([
                                 transforms.ToTensor(),
                                 transforms.Normalize(
                                     (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                             ]))

    val = datasets.CIFAR10(root="data", train=False, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize(
                                   (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                           ]))
    return train, val


def load_block():
    data_folder_path = os.getcwd()
    data_file_path = data_folder_path + \
        '/data/randact_traj_length_100_n_trials_1000_n_contexts_1.npy'

    train = BlockDataset(data_file_path, train=True,
                         transform=transforms.Compose([
                             transforms.ToTensor(),
                             transforms.Normalize(
                                 (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                         ]))

    val = BlockDataset(data_file_path, train=False,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize(
                               (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                       ]))
    return train, val


def load_latent_block():
    data_folder_path = os.getcwd()
    data_file_path = data_folder_path + \
        '/data/latent_e_indices.npy'

    train = LatentBlockDataset(data_file_path, train=True,
                               transform=None)

    val = LatentBlockDataset(data_file_path, train=False,
                             transform=None)
    return train, val


def pad_collate_fn(batch):
    """
    Collate de FAWN: asegura 6 símbolos OFDM por grid.
    Si un grid tiene menos de 6 símbolos, se rellena por los dos lados replicando
    los bordes; si tiene más, se recorta. Es por si algún dato viene mal.
    """
    tensors, labels = zip(*batch)
    target_width = 6

    padded_tensors = []
    for t in tensors:
        t = t.float()
        if t.ndim == 3:
            w = t.shape[-1]
            if w < target_width:
                diff = target_width - w
                pad_left = diff // 2
                pad_right = diff - pad_left
                t = F.pad(t, (pad_left, pad_right), mode="replicate")
            elif w > target_width:
                t = t[:, :, :target_width]
        padded_tensors.append(t)

    # labels como lista de strings (evita error de torch.tensor con texto)
    return torch.stack(padded_tensors, dim=0), list(labels)


def caez_collate_fn(batch):
    """Apila los tensores (ya con su forma final) y deja los nombres como lista.
    Se usa en CAEZ, Fraunhofer, GIROS, 5GmmGesture, DISC-A y DISC-B."""
    tensors, labels = zip(*batch)
    return torch.stack([t.float() for t in tensors], dim=0), list(labels)


def data_loaders(train_data, val_data, batch_size):
    train_loader = DataLoader(train_data,
                              batch_size=batch_size,
                              shuffle=True,
                              pin_memory=True)
    val_loader = DataLoader(val_data,
                            batch_size=batch_size,
                            shuffle=True,
                            pin_memory=True)
    return train_loader, val_loader


def split_80_10_10(dataset):
    """División 80% train, 10% val, 10% test con semilla fija (la misma en todos los datasets)."""
    return torch.utils.data.random_split(
        dataset, [0.8, 0.1, 0.1], generator=torch.Generator().manual_seed(42)
    )


def make_loaders(training_data, validation_data, batch_size, collate_fn, workers=2):
    pin_memory = torch.cuda.is_available()
    training_loader = DataLoader(
        training_data, batch_size=batch_size, num_workers=workers,
        pin_memory=pin_memory, shuffle=True, collate_fn=collate_fn,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=batch_size, num_workers=workers,
        pin_memory=pin_memory, shuffle=False, collate_fn=collate_fn,
    )
    return training_loader, validation_loader


def sampled_variance(training_data, n_max=20000, real_height=None, rows=None, workers=2):
    """
    Varianza del train estimada con una muestra fija de hasta n_max grids (semilla 0,
    así sale el mismo valor en cada ejecución). Con real_height se ignoran las filas
    de padding (solo cuentan las real_height primeras filas). Con rows solo cuentan
    esas filas (DISC-A: las 59 reales, sin el relleno; DISC-B: sin la raya central).
    """
    n_var = min(n_max, len(training_data))
    var_idx = torch.randperm(
        len(training_data), generator=torch.Generator().manual_seed(0)
    )[:n_var].tolist()
    var_loader = DataLoader(
        torch.utils.data.Subset(training_data, var_idx),
        batch_size=256, num_workers=workers,
        shuffle=False, collate_fn=caez_collate_fn,
    )
    total_sum, total_sq, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, _ in tqdm(var_loader, desc="Calculando varianza", unit="lote", dynamic_ncols=True):
            if real_height is not None:
                x = x[:, :, :real_height, :]
            if rows is not None:
                x = x[:, :, rows, :]
            x = x.double()
            total_sum += x.sum().item()
            total_sq += (x ** 2).sum().item()
            total_n += x.numel()
    mean = total_sum / total_n
    var = float(total_sq / total_n - mean ** 2)
    print(f"--> Varianza de train (estimada con {n_var} grids): {var:.6e}")
    return var


def load_data_and_data_loaders(dataset_name, batch_size):
    if dataset_name == 'CIFAR10':
        training_data, validation_data = load_cifar()
        training_loader, validation_loader = data_loaders(
            training_data, validation_data, batch_size)
        x_train_var = np.var(training_data.data / 255.0)

    elif dataset_name == 'BLOCK':
        training_data, validation_data = load_block()
        training_loader, validation_loader = data_loaders(
            training_data, validation_data, batch_size)
        x_train_var = np.var(training_data.data / 255.0)

    elif dataset_name == 'LATENT_BLOCK':
        training_data, validation_data = load_latent_block()
        training_loader, validation_loader = data_loaders(
            training_data, validation_data, batch_size)
        x_train_var = np.var(training_data.data)

    elif "FAWN" in dataset_name:
        # (2, 360, 6), sin padding
        fawn_dataset = FAWNGridSymbolTensorDataset(FAWN_ROOT_DIR)
        training_data, validation_data, test_dataset = split_80_10_10(fawn_dataset)
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, pad_collate_fn)

        # Varianza recorriendo todo el train (como en los resultados ya obtenidos)
        variances = []
        with torch.no_grad():
            for x, _ in training_loader:
                variances.append(torch.var(x.float(), unbiased=False).item())
        x_train_var = float(np.mean(variances))

    elif "CAEZ" in dataset_name:
        # (1, 273, 10) con padding de ceros a (1, 276, 10)
        caez_dataset = CAEZGridTensorDataset(CAEZ_ROOT_DIR)
        training_data, validation_data, test_dataset = split_80_10_10(caez_dataset)
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        # Solo las 273 filas reales
        x_train_var = sampled_variance(training_data, real_height=273)

    elif "FRAUNHOFER" in dataset_name:
        # (1, 49, 6) con padding de ceros a (1, 52, 6)
        fr_dataset = FraunhoferTensorDataset(FRAUNHOFER_ROOT_DIR)
        training_data, validation_data, test_dataset = split_80_10_10(fr_dataset)
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        # Dataset pequeño: se recorre entero. Solo las 49 filas reales.
        x_train_var = sampled_variance(
            training_data, n_max=len(training_data), real_height=FRAUNHOFER_TAPS)

    elif "GIROS" in dataset_name:
        # (2, 540, 14), sin padding y sin etiquetas de presencia
        giros_dataset = GIROSTensorDataset(GIROS_ROOT_DIR)
        training_data, validation_data, test_dataset = split_80_10_10(giros_dataset)
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        x_train_var = sampled_variance(training_data)

    elif "5GMMGESTURE" in dataset_name:
        # (1, 50, 56): 50 haces Tx x 56 haces Rx, sin padding (con 2 x 2 no hace falta)
        mm_dataset = MMGestureTensorDataset(MMGESTURE_ROOT_DIR)
        training_data, validation_data, test_dataset = split_80_10_10(mm_dataset)
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        x_train_var = sampled_variance(training_data)

    elif "DISCA" in dataset_name:
        # (1, 64, 64): 64 velocidades x 64 instantes. Las filas 30-34 son relleno (ceros).
        # El reparto NO es aleatorio por trozo: viene de split_disca.csv (por grabación),
        # para que trozos de una misma grabación no estén a la vez en train y en test.
        training_data = DISCATensorDataset(DISCA_ROOT_DIR, split="train")
        validation_data = DISCATensorDataset(DISCA_ROOT_DIR, split="val")
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        # Dataset pequeño: se recorre entero. Solo las 59 filas reales.
        x_train_var = sampled_variance(
            training_data, n_max=len(training_data), rows=DISCA_FILAS_REALES)

    elif "DISCB" in dataset_name:
        # (1, 64, 64): 64 velocidades x 64 instantes, todas con datos. Las filas 31-33 son la
        # raya de velocidad cero: se entrena con ellas, pero no cuentan en la varianza ni en
        # el NMSE principal. Reparto por grabación desde split_discb.csv.
        training_data = DISCBTensorDataset(DISCB_ROOT_DIR, split="train")
        validation_data = DISCBTensorDataset(DISCB_ROOT_DIR, split="val")
        training_loader, validation_loader = make_loaders(
            training_data, validation_data, batch_size, caez_collate_fn)
        x_train_var = sampled_variance(
            training_data, n_max=len(training_data), rows=DISCB_FILAS_SIN_CENTRO)

    else:
        raise ValueError(
            f'Invalid dataset: {dataset_name} is not supported.')

    return training_data, validation_data, training_loader, validation_loader, x_train_var


def readable_timestamp():
    return time.ctime().replace('  ', ' ').replace(
        ' ', '_').replace(':', '_').lower()


def save_model_and_results(model, results, hyperparameters, filename):
    results_to_save = {
        'model': model.state_dict(),
        'results': results,
        'hyperparameters': hyperparameters
    }

    # Si filename es una ruta absoluta o termina en .pth, úsala directamente
    if filename and (os.path.isabs(filename) or filename.endswith('.pth')):
        save_path = filename
    else:
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        base_dir = os.path.join(os.getcwd(), 'results')
        save_path = os.path.join(base_dir, f"{filename}_{timestamp}.pth" if filename else f"vqvae_{timestamp}.pth")

    # Crea automáticamente todas las carpetas intermedias si no existen
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    torch.save(results_to_save, save_path)