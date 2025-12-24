import json
import os
from typing import Dict, Any
from utils.types import Codebook, parse_codebook_from_text

def load_config(path: str = './configs/config.json') -> Dict[str, Any]:
    """Loads the configuration file for a given dataset."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file for dataset not found at {path}")

def load_codebook(dataset: str, data_path: str = './data') -> Codebook:
    """Loads the initial codebook for a given dataset and returns structured Codebook."""
    codebook_file = os.path.join(data_path, dataset, 'codebook.txt')
    try:
        with open(codebook_file, 'r', encoding="utf8") as f:
            codebook_text = f.read()
            return parse_codebook_from_text(codebook_text)
    except FileNotFoundError:
        raise FileNotFoundError(f"Codebook file not found at {codebook_file}")