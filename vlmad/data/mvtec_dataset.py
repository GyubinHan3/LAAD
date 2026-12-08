"""MVTec dataset utilities for anomaly detection."""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class MVTecDataset(Dataset):
    """PyTorch Dataset for MVTec anomaly detection."""
    
    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str = "test",
        transform=None,
        mask_transform=None,
    ):
        """
        Initialize MVTec dataset.
        
        Args:
            root_dir: Root directory of MVTec dataset
            category: Product category (e.g., "hazelnut", "cable")
            split: Dataset split ("train" or "test")
            transform: Transform for images
            mask_transform: Transform for masks
        """
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.mask_transform = mask_transform
        
        self.samples = self._load_samples()
    
    def _load_samples(self) -> List[Tuple[str, Optional[str], str]]:
        """Load dataset samples."""
        samples = []
        
        category_path = self.root_dir / self.category
        split_path = category_path / self.split
        gt_path = category_path / "ground_truth"
        
        if not split_path.exists():
            raise ValueError(f"Split path does not exist: {split_path}")
        
        # Process each defect type
        for defect_dir in split_path.iterdir():
            if not defect_dir.is_dir():
                continue
            
            defect_type = defect_dir.name
            
            # Get corresponding ground truth directory
            gt_defect_path = gt_path / defect_type if defect_type != "good" else None
            
            # Process each image
            for image_file in sorted(defect_dir.glob("*.png")):
                image_path = str(image_file)
                
                # Get mask path
                mask_path = None
                if gt_defect_path and gt_defect_path.exists():
                    # Try with _mask suffix
                    mask_name = image_file.name.replace('.png', '_mask.png')
                    mask_file = gt_defect_path / mask_name
                    
                    if not mask_file.exists():
                        # Try without suffix
                        mask_file = gt_defect_path / image_file.name
                    
                    if mask_file.exists():
                        mask_path = str(mask_file)
                
                samples.append((image_path, mask_path, defect_type))
        
        return samples
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get dataset item."""
        image_path, mask_path, defect_type = self.samples[idx]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Load mask if available
        if mask_path:
            mask = Image.open(mask_path).convert('L')
        else:
            # Create empty mask for "good" samples
            mask = Image.new('L', image.size, 0)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if self.mask_transform:
            mask = self.mask_transform(mask)
        
        return {
            'image': image,
            'mask': mask,
            'image_path': image_path,
            'mask_path': mask_path,
            'defect_type': defect_type,
            'is_anomaly': defect_type != 'good',
        }


class MVTecEvaluator:
    """Evaluator for MVTec dataset."""
    
    def __init__(self, mvtec_root: str = "/datasets2/mvtec"):
        """Initialize MVTec evaluator."""
        self.mvtec_root = Path(mvtec_root)
        self.categories = self._get_categories()
    
    def _get_categories(self) -> List[str]:
        """Get list of MVTec categories."""
        categories = []
        for item in self.mvtec_root.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                categories.append(item.name)
        return sorted(categories)
    
    def get_test_samples(
        self, category: str
    ) -> List[Tuple[str, Optional[str], str]]:
        """
        Get test samples for a category.
        
        Args:
            category: Category name
            
        Returns:
            List of (image_path, mask_path, defect_type) tuples
        """
        dataset = MVTecDataset(
            root_dir=str(self.mvtec_root),
            category=category,
            split="test",
        )
        return dataset.samples
    
    def evaluate_predictions(
        self,
        predictions: Dict[str, np.ndarray],
        ground_truths: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """
        Evaluate predictions against ground truth.
        
        Args:
            predictions: Dictionary mapping image paths to predicted masks
            ground_truths: Dictionary mapping image paths to ground truth masks
            
        Returns:
            Dictionary of evaluation metrics
        """
        from ..evaluation.metrics import calculate_metrics
        
        all_metrics = []
        
        for image_path, pred_mask in predictions.items():
            if image_path in ground_truths:
                gt_mask = ground_truths[image_path]
                metrics = calculate_metrics(pred_mask, gt_mask)
                all_metrics.append(metrics)
        
        # Average metrics
        if not all_metrics:
            return {}
        
        avg_metrics = {}
        for key in all_metrics[0].__dict__.keys():
            values = [getattr(m, key) for m in all_metrics]
            avg_metrics[key] = np.mean(values)
        
        return avg_metrics
    
    def save_results(
        self,
        results: Dict,
        output_path: str,
    ):
        """Save evaluation results."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")