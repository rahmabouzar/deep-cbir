"""Fonctions partagées : scan des bases, prétraitement, modèles, distances."""
import json, re
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from PIL import Image

import config as C


# ------------------------------------------------- Accès aux images (disque ou Hugging Face)
HF_REPO = "rahmabouzar/deep-cbir-data"
RACINES = {"Corel-1K", "Corel-5K", "Corel-10K", "CIFAR100", "paris_1", "paris_2", "oxbuild_images"}


def chemin_relatif(path) -> str:
    """Chemin relatif au dépôt de données, ex. 'Corel-1K/Corel-1K/africans/0.jpg'.
    Les manifestes contiennent des chemins absolus Windows : on garde la partie à partir du dossier de la base."""
    parts = PureWindowsPath(str(path)).parts
    for i, s in enumerate(parts):
        if s in RACINES:
            return "/".join(parts[i:])
    return "/".join(parts[-3:])


@lru_cache(maxsize=4096)
def resolve_image(path: str) -> str:
    """Retourne un fichier lisible : chemin d'origine, sinon DATA_DIR, sinon téléchargement depuis Hugging Face."""
    if Path(path).exists():
        return path
    rel = chemin_relatif(path)
    local = C.DATA_DIR / rel
    if local.exists():
        return str(local)
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_REPO, rel, repo_type="dataset")
    except Exception as e:
        raise FileNotFoundError(f"Image introuvable en local et sur Hugging Face ({HF_REPO}) : {rel}") from e


# ------------------------------------------------------------------ Données
LAST_TOTAL = {}   # clé -> nb d'images trouvées sur le disque (avant échantillonnage)


def find_root(key: str) -> Path:
    cfg = C.DATASETS[key]
    for r in cfg["roots"]:
        p = C.DATA_DIR / r
        if p.exists():
            if cfg.get("find_dir"):               # ex. CIFAR100/**/TEST (casse ignorée)
                for d in sorted(p.rglob("*")):
                    if d.is_dir() and d.name.lower() == cfg["find_dir"]:
                        return d
                continue
            return p
    raise FileNotFoundError(
        f"[{key}] dossier introuvable. Cherché dans {C.DATA_DIR} : {cfg['roots']}")


def scan_dataset(key: str, preset: str = "full", cap: int = None) -> pd.DataFrame:
    """Parcourt la base et retourne un DataFrame (path, class_name, label, ...)."""
    cfg, root = C.DATASETS[key], find_root(key)
    rx = re.compile(cfg["class_regex"]) if "class_regex" in cfg else None
    dirs = [root / s for s in cfg["subdirs"] if (root / s).exists()] if cfg.get("subdirs") else [root]
    if not dirs:
        raise FileNotFoundError(f"[{key}] sous-dossiers {cfg['subdirs']} introuvables dans {root}")
    rows = []
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in cfg["exts"]:
                continue
            cls = p.parent.name
            if rx:
                m = rx.search(p.name.lower())
                if m:
                    cls = m.group(1)
                elif cfg.get("strict_regex"):
                    continue
            rows.append((str(p), cls))
    df = pd.DataFrame(rows, columns=["path", "class_name"]).drop_duplicates("path")
    if df.empty:
        raise RuntimeError(f"[{key}] aucune image trouvée dans {root}")
    LAST_TOTAL[key] = len(df)
    cap = cap if cap else C.PRESETS[preset].get(key)   # --cap-per-class prioritaire
    if cap:
        df = (df.sample(frac=1, random_state=C.SEED)      # mélange reproductible
                .groupby("class_name").head(cap)
                .sort_values("path"))
    df = df.reset_index(drop=True)
    names = sorted(df["class_name"].unique(), key=lambda s: (len(s), s) if s.isdigit() else (0, s))
    df["label"] = df["class_name"].map({n: i for i, n in enumerate(names)})
    return df


def load_manifest(key: str) -> pd.DataFrame:
    return pd.read_csv(C.MANIFESTS / f"{key}.csv", dtype={"class_name": str})   # classes numériques (Corel-5K/10K) = texte


def class_names(df: pd.DataFrame) -> list:
    return df.drop_duplicates("label").sort_values("label")["class_name"].tolist()


# ------------------------------------------------------------- Prétraitement
def load_rgb(path: str, size: int = C.IMG_SIZE) -> Image.Image:
    img = Image.open(resolve_image(str(path)))
    if img.format == "JPEG":              # décodage JPEG réduit : gros gain de temps (Paris)
        img.draft("RGB", (size, size))
    return img.convert("RGB")


def get_transform():
    from torchvision import transforms as T
    return T.Compose([T.Resize((C.IMG_SIZE, C.IMG_SIZE)), T.ToTensor(),
                      T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)])


# ------------------------------------------------------------------- Modèles
def build_model(name: str, pretrained: bool = True):
    """Retourne un nn.Module qui sort un vecteur (B, d) -- couche GAP / fc7."""
    import torch.nn as nn
    import torchvision.models as M
    if name == "squeezenet1_1":
        m = M.squeezenet1_1(weights=(M.SqueezeNet1_1_Weights.DEFAULT if pretrained else None))
        net = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())      # 512
    elif name == "mobilenet_v3_small":
        m = M.mobilenet_v3_small(weights=(M.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None))
        net = nn.Sequential(m.features, m.avgpool, nn.Flatten())                    # 576
    elif name == "resnet18":
        m = M.resnet18(weights=(M.ResNet18_Weights.DEFAULT if pretrained else None)); m.fc = nn.Identity(); net = m   # 512
    elif name == "resnet50":
        m = M.resnet50(weights=(M.ResNet50_Weights.DEFAULT if pretrained else None)); m.fc = nn.Identity(); net = m   # 2048
    elif name == "vgg16":
        m = M.vgg16(weights=(M.VGG16_Weights.DEFAULT if pretrained else None))
        net = nn.Sequential(m.features, m.avgpool, nn.Flatten(), *list(m.classifier)[:5])   # 4096 (fc7)
    else:
        raise ValueError(name)
    return net.eval()


# ------------------------------------------------------- Caractéristiques
def feat_path(ds, model): return C.FEATURES / f"{ds}__{model}.npy"
def meta_path(ds, model): return C.FEATURES / f"{ds}__{model}.json"


def _fichier_hf(rel: str) -> str:
    """Télécharge (avec cache local) un fichier du dépôt Hugging Face des données."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, rel, repo_type="dataset")


_DISTANT = {"t": 0.0, "fichiers": {}, "erreur": ""}      # fichiers de descripteurs trouvés sur Hugging Face : (base, modèle, ext) -> chemin


def _lister_distant():
    """Liste les fichiers `<base>__<modèle>.npy|json` du dépôt Hugging Face, où qu'ils soient rangés.
    La liste est actualisée toutes les minutes : ni un échec ni une liste périmée ne restent mémorisés."""
    import time
    if time.time() - _DISTANT["t"] < 60:                  # la liste est relue au plus toutes les 60 s, même si elle n'est pas vide
        return _DISTANT["fichiers"]
    _DISTANT["t"] = time.time()
    try:
        from huggingface_hub import list_repo_files
        fich = {}
        for f in list_repo_files(HF_REPO, repo_type="dataset"):
            p = Path(f)
            if "__" in p.stem and p.suffix in (".npy", ".json"):
                ds, m = p.stem.split("__", 1)
                if ds in C.DATASETS and m in C.MODELS and "_shards" not in f:      # ignore les fichiers temporaires et les noms inconnus
                    fich[(ds, m, p.suffix)] = f
        _DISTANT["fichiers"], _DISTANT["erreur"] = fich, ("" if fich else "aucun fichier « <base>__<modèle>.npy » dans le dépôt")
    except Exception as e:
        _DISTANT["erreur"] = f"{type(e).__name__}: {e}"[:200]
    return _DISTANT["fichiers"]


def fichiers_distants() -> list:
    """Noms des fichiers de descripteurs vus sur Hugging Face (pour le diagnostic)."""
    return sorted(Path(f).name for f in _lister_distant().values())


def erreur_distante() -> str:
    _lister_distant()
    return _DISTANT["erreur"]


def _chemin_distant(ds, model, ext):
    f = _lister_distant().get((ds, model, ext)) or f"features/{ds}__{model}{ext}"
    return Path(_fichier_hf(f))


def load_features(ds: str, model: str, mmap: bool = False) -> np.ndarray:
    """Descripteurs d'une base : fichier local, sinon fichier `<base>__<modèle>.npy` du dépôt Hugging Face (ex. VGG-16, trop gros pour GitHub)."""
    p = feat_path(ds, model)
    if not p.exists():
        p = _chemin_distant(ds, model, ".npy")
    return np.load(p, mmap_mode="r" if mmap else None)


def load_meta(ds: str, model: str) -> dict:
    p = meta_path(ds, model)
    if not p.exists():
        p = _chemin_distant(ds, model, ".json")
    return json.loads(p.read_text(encoding="utf-8"))


def available_pairs(remote: bool = False):
    """Couples (base, modèle) dont les descripteurs existent ; avec remote=True, ceux du dépôt Hugging Face s'ajoutent."""
    out = []
    for p in sorted(C.FEATURES.glob("*__*.npy")):
        ds, m = p.stem.split("__", 1)
        out.append((ds, m))
    if remote:
        out = sorted(set(out) | {(d, m) for d, m, e in _lister_distant() if e == ".npy"})
    return out


# ------------------------------------------------------------------ Distances
def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def pairwise(Q: np.ndarray, DB: np.ndarray, metric: str) -> np.ndarray:
    """Matrice (nQ, nDB) de distances. cosinus = 1 - cos ; euclidienne = L2."""
    Q, DB = Q.astype(np.float32), DB.astype(np.float32)
    if metric == "cosinus":
        return 1.0 - l2norm(Q) @ l2norm(DB).T
    d2 = (Q ** 2).sum(1)[:, None] + (DB ** 2).sum(1)[None, :] - 2.0 * Q @ DB.T
    return np.sqrt(np.maximum(d2, 0.0))


def top_k(F: np.ndarray, qvec: np.ndarray, metric: str, k: int, exclude: int = None):
    """Étape 3 : indices + distances des k images les plus proches du vecteur requête."""
    d = pairwise(qvec[None, :], F, metric)[0]
    if exclude is not None:
        d[exclude] = np.inf
    idx = np.argpartition(d, min(k, len(d) - 1))[:k]
    idx = idx[np.argsort(d[idx])]
    return idx, d[idx]


# ------------------------------------------------------------------ Libellés des anciens résultats
def relabel_G(G):
    """metrics_global.csv garde le libellé écrit au moment de l'évaluation (l'étape 4 est incrémentale) :
    on le remplace par le libellé actuel de config.py à la lecture."""
    if G is not None and "dataset" in G.columns and "dataset_nom" in G.columns:
        G = G.copy()
        G["dataset_nom"] = G["dataset"].map(lambda d: C.DATASETS[d]["label"] if d in C.DATASETS else d)
    return G


def relabel_ST(ST):
    """Même chose pour etape1_stats.json (champ « nom »)."""
    if ST:
        for k, s in ST.items():
            if k in C.DATASETS and isinstance(s, dict):
                s["nom"] = C.DATASETS[k]["label"]
    return ST


# ------------------------------------------------------------------ Vecteur d'une image isolée (requête téléversée / perturbée)
_NETS = {}


def vecteur_image(model: str, img) -> np.ndarray:
    """Descripteur d'une image PIL avec le modèle `model` (PyTorch requis ; le réseau est chargé une seule fois)."""
    import torch
    if model not in _NETS:
        _NETS[model] = build_model(model)
    with torch.inference_mode():
        return _NETS[model](get_transform()(img.convert("RGB"))[None]).float().cpu().numpy()[0]
