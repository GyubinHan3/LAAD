"""I/O utility functions for VLMAD."""

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Union
import torch
import numpy as np


def save_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_attention(
    attention_weights: list,
    filepath: Union[str, Path],
    format: str = "pt"
) -> None:
    """
    Save attention weights to file.
    
    Args:
        attention_weights: List of attention tensors
        filepath: Path to save file
        format: Save format ('pt' for PyTorch, 'npz' for NumPy)
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "pt":
        torch.save(attention_weights, filepath)
    elif format == "npz":
        # Convert to numpy and save
        np_weights = {}
        for i, weight in enumerate(attention_weights):
            if isinstance(weight, torch.Tensor):
                np_weights[f"layer_{i}"] = weight.cpu().numpy()
            else:
                np_weights[f"layer_{i}"] = weight
        np.savez_compressed(filepath, **np_weights)
    else:
        raise ValueError(f"Unknown format: {format}")


def load_attention(
    filepath: Union[str, Path],
    device: str = "cpu"
) -> list:
    """
    Load attention weights from file.
    
    Args:
        filepath: Path to attention file
        device: Device to load tensors to
        
    Returns:
        List of attention tensors
    """
    filepath = Path(filepath)
    
    if filepath.suffix == ".pt":
        weights = torch.load(filepath, map_location=device)
    elif filepath.suffix == ".npz":
        # Load numpy and convert to torch
        np_data = np.load(filepath)
        weights = []
        for i in range(len(np_data.files)):
            key = f"layer_{i}"
            if key in np_data:
                weights.append(torch.from_numpy(np_data[key]).to(device))
    else:
        raise ValueError(f"Unknown file format: {filepath.suffix}")
    
    return weights


def save_pickle(data: Any, filepath: Union[str, Path]) -> None:
    """
    Save data to pickle file.
    
    Args:
        data: Data to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load data from pickle file.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path