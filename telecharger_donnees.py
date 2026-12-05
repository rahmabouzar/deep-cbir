"""Télécharge les bases depuis Hugging Face (rahmabouzar/deep-cbir-data), sans le dossier paris (fragmenté en paris_1, paris_2, oxbuild_images).

Usage :  python telecharger_donnees.py            # télécharge dans ../donnees
         python telecharger_donnees.py D:\\donnees  # ou dans un autre dossier
Puis :   set CBIR_DATA_DIR=<ce dossier>            (PowerShell : $env:CBIR_DATA_DIR="<ce dossier>")
"""
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

cible = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "donnees"
snapshot_download(repo_id="rahmabouzar/deep-cbir-data", repo_type="dataset", local_dir=cible,
                  ignore_patterns=["paris/*", ".gitattributes"], max_workers=8)
print("Données prêtes dans :", cible)
print("Définir CBIR_DATA_DIR =", cible)
