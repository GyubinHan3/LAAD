#!/usr/bin/env python3
"""Quick start example for VLMAD."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmad.models.qwen_detector import Qwen25VLAnomalyDetector
from vlmad.evaluation.metrics import calculate_metrics
from vlmad.visualization.attention_viz import visualize_results
import numpy as np
from PIL import Image


def main():
    """Run a simple anomaly detection example."""
    
    # Initialize detector
    print("Initializing Qwen2.5-VL anomaly detector...")
    detector = Qwen25VLAnomalyDetector(
        model_name="Qwen/Qwen2.5-VL-7B-Instruct",
        attention_sum_threshold=0.1,
        entropy_threshold=3.0,
        device="cuda"  # Change to "cpu" if no GPU
    )
    
    # Example image path (replace with your image)
    image_path = "/datasets2/mvtec/hazelnut/test/crack/006.png"
    mask_path = "/datasets2/mvtec/hazelnut/ground_truth/crack/006.png"
    
    # Define anomaly detection prompt
    prompt = "Describe any defects, anomalies, or unusual features in this industrial product image."
    
    print(f"\nProcessing image: {image_path}")
    print(f"Prompt: {prompt}")
    
    # Process image
    metadata = detector.process_image_for_anomaly(image_path, prompt)
    
    print(f"\nModel response: {metadata['generated_text']}")
    
    # Extract attention maps
    print("\nExtracting attention maps...")
    attention_map = detector.extract_attention_maps(metadata)
    
    if attention_map is not None:
        print(f"Attention map shape: {attention_map.shape}")
        
        # Generate segmentation mask
        image = Image.open(image_path)
        target_size = (image.height, image.width)
        
        print("\nGenerating segmentation mask...")
        pred_mask = detector.attention_to_segmentation_mask(
            attention_map,
            target_size,
            threshold_percentile=90
        )
        
        # Evaluate if ground truth is available
        if os.path.exists(mask_path):
            print("\nEvaluating against ground truth...")
            gt_mask = np.array(Image.open(mask_path).convert('L'))
            
            metrics = calculate_metrics(pred_mask, gt_mask)
            
            print("\nSegmentation Metrics:")
            print(f"  IoU: {metrics.iou:.3f}")
            print(f"  Dice: {metrics.dice:.3f}")
            print(f"  F1 Score: {metrics.f1_score:.3f}")
            print(f"  Precision: {metrics.precision:.3f}")
            print(f"  Recall: {metrics.recall:.3f}")
            print(f"  Pixel Accuracy: {metrics.pixel_accuracy:.3f}")
        
        # Save visualization
        output_path = "anomaly_detection_result.png"
        print(f"\nSaving visualization to {output_path}")
        
        # Simple visualization (you can enhance this)
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')
        
        # Attention heatmap
        axes[1].imshow(attention_map, cmap='jet')
        axes[1].set_title("Attention Heatmap")
        axes[1].axis('off')
        
        # Predicted mask
        axes[2].imshow(pred_mask, cmap='gray')
        axes[2].set_title("Predicted Anomaly Mask")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print("Done!")
    else:
        print("No valid attention maps found.")


if __name__ == "__main__":
    main()