import os

# Ruta base del almacenamiento de datos, elegida automáticamente:
#   1. Variable de entorno DISCO6G_DATA, si está definida (para forzar una ruta concreta)
#   2. /data, si existe (servidor con GPU)
#   3. /home/alfonso.inigo/disco6g-data (local)
_GPU_DATA_DIR = "/data"
_LOCAL_DATA_DIR = "/home/alfonso.inigo/disco6g-data"

if os.environ.get("DISCO6G_DATA"):
    DATA_BASE_DIR = os.environ["DISCO6G_DATA"]
elif os.path.isdir(os.path.join(_GPU_DATA_DIR, "datasets")):
    DATA_BASE_DIR = _GPU_DATA_DIR
else:
    DATA_BASE_DIR = _LOCAL_DATA_DIR

print(f"--> DATA_BASE_DIR = {DATA_BASE_DIR}")

# Rutas dependientes
FAWN_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/medidas-fawn/3gpp/tensored/torch.float8_e4m3fn")
# FAWN mantiene la estructura que ya tenías: vqvae-models/torch.float32/nembeddings{K}/model.pth
FAWN_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/medidas-fawn/3gpp/vqvae-models/torch.float32")
FAWN_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/medidas-fawn/3gpp/vqvaed")

CAEZ_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/caez/caez_5g_outdoor/tensored/torch.float8_e4m3fn")
# Modelos: vqvae-models/nembeddings{K}/model.pth
CAEZ_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/caez/caez_5g_outdoor/vqvae-models")
# Reconstrucciones del compressor: vqvaed/torch.float8_e4m3fn_{K}/
CAEZ_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/caez/caez_5g_outdoor/vqvaed")
#GIROS_LABELS_CSV = os.path.join(DATA_BASE_DIR, "datasets/GIROS/dataset_12-03/detection_log.csv")

FRAUNHOFER_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/fraunhofer5G/preprocessed_test_tensored/torch.float8_e4m3fn")
FRAUNHOFER_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/fraunhofer5G/vqvae-models-ema")
FRAUNHOFER_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/fraunhofer5G/vqvaed_ema")

GIROS_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/GIROS/dataset_12-03/tensored_grid/torch.float32")
GIROS_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/GIROS/dataset_12-03/vqvae-models-ema")
GIROS_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/GIROS/dataset_12-03/vqvaed_ema")

MMGESTURE_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/5GmmGesture/tensored/torch.float8_e4m3fn")
MMGESTURE_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/5GmmGesture/vqvae-models-ema")
MMGESTURE_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/5GmmGesture/vqvaed_ema")

DISCA_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_a/tensored/torch.float8_e4m3fn")
DISCA_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_a/vqvae-models-ema")
DISCA_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_a/vqvaed_ema")

# DISC-B SINGLE: desde el 14/12/2026 todo está en disc_b/single/
DISCB_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_b/single/tensored/torch.float8_e4m3fn")
DISCB_MODELS_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_b/single/vqvae-models-ema")
DISCB_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_b/single/vqvaed_ema")

# DISC-B MULTIPLE (solo ancho 61, rellenado a 64 filas): de momento se prueban los modelos de
# SINGLE, así que DISCBM_MODELS_DIR apunta a los de SINGLE. Las reconstrucciones van a
# multiple/vqvaed_modelo_single_ema para no mezclarlas con las de un modelo propio futuro.
DISCBM_ROOT_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_b/multiple/tensored/torch.float8_e4m3fn")
DISCBM_MODELS_DIR = DISCB_MODELS_DIR
DISCBM_RECON_DIR = os.path.join(DATA_BASE_DIR, "datasets/DISC/disc_b/multiple/vqvaed_modelo_single_ema")