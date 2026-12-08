# VLMAD: Vision-Language Model Anomaly Detection

A comprehensive framework for industrial anomaly detection using Large Vision-Language Models (LVLMs), with integrated Qwen2.5-VL support and token-to-pixel mapping for segmentation.

## 🎯 Key Features

- **Qwen2.5-VL Integration**: Full support with accurate token-to-pixel mapping (1 token = 2×2 patches)
- **Token-Level Segmentation**: Convert vision token attention to pixel-level segmentation masks
- **Attention-Based Localization**: Extract and visualize model attention patterns
- **MVTec Integration**: Full support for MVTec anomaly detection dataset
- **Comprehensive Evaluation**: IoU, Dice, F1, AUROC, AUPRC metrics
- **Flexible Configuration**: Support for different resolution settings

## 🚀 Quick Start

```bash
# Set up environment
export HF_HUB_CACHE='/scratch2/MIR_LAB/cache/huggingface/hub/'

# Run segmentation pipeline with pixi
fish -c 'pixi run python create_segmentation_pipeline.py'
```

## 📁 Project Structure

```
VLMAD/
├── vlmad/                          # Main package
│   ├── models/                     # Model implementations
│   │   ├── base.py                # Base model classes
│   │   ├── qwen_detector.py       # Basic Qwen implementation
│   │   └── qwen_detector_integrated.py # Qwen with token mapping
│   ├── utils/                      # Utility functions
│   │   └── qwen_img_token_mapper.py # Token-to-pixel mapping
│   ├── data/                       # Data loading
│   ├── evaluation/                 # Metrics
│   └── visualization/              # Visualization tools
├── create_segmentation_pipeline.py # Complete demo pipeline
├── QWEN25VL_DOCUMENTATION.md      # Detailed documentation
└── README.md                       # This file
```

## 🔧 Installation

### Using Pixi (Recommended)

```bash
# The project uses pixi for environment management
# Install pixi if not already installed
curl -fsSL https://pixi.sh/install.sh | bash

# Install dependencies
pixi install
```

### Manual Installation

```bash
pip install -r requirements.txt
```

## 📊 Usage

### Segmentation Pipeline

```python
from vlmad.models.qwen_detector_integrated import Qwen25VLIntegratedDetector

# Initialize detector with token mapping
detector = Qwen25VLIntegratedDetector(
    min_pixels=512 * 28 * 28,  # Medium resolution
    max_pixels=512 * 28 * 28
)

# Process image
metadata = detector.process_image_for_anomaly(image_path, prompt)

# Access token-to-pixel mapping
token_mapping = metadata['token_mapping']
token_boxes = token_mapping['token_boxes']

# Each box maps a token to pixel coordinates
for box in token_boxes:
    print(f"Token {box['seq_idx']} -> pixels ({box['x0']},{box['y0']}) to ({box['x1']},{box['y1']})")
```

### Complete Pipeline Demo

```bash
# Run the full pipeline with visualization
python create_segmentation_pipeline.py
```

This generates:
- `*_pipeline.png`: Comprehensive visualization showing token mapping and segmentation
- `*_results.json`: Processing metadata and statistics

## 🧠 Method Overview

### Token-to-Pixel Mapping
The key innovation is accurate mapping between vision tokens and image pixels:
- Each vision token represents a 2×2 patch region
- Each patch is 14×14 pixels (total 28×28 pixels per token)
- Enables precise localization of attention to image regions

### Pipeline Steps
1. **Image Processing**: Resize and tokenize input image
2. **Token Mapping**: Map each vision token to pixel coordinates
3. **Attention Extraction**: Get attention scores for each token
4. **Segmentation**: Convert token attention to pixel-level masks
5. **Visualization**: Display results with multiple views

## 📈 Key Findings

- **Token Ratio**: Confirmed 1:4 token-to-patch ratio across all resolutions
- **Resolution Support**: Works with flexible resolution settings
- **Text Accuracy**: Model accurately describes defects in text
- **Spatial Challenge**: Attention-based localization remains limited

## 📄 Documentation

See `QWEN25VL_DOCUMENTATION.md` for:
- Detailed implementation notes
- Technical findings
- Resolution configurations
- Current limitations

## 🤝 Environment Variables

```bash
# Required for Hugging Face model cache
export HF_HUB_CACHE='/scratch2/MIR_LAB/cache/huggingface/hub/'

# If using fish shell with pixi
fish -c 'pixi run python script.py'
```

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Qwen2.5-VL model developers
- MVTec dataset creators
- Open-source community# LAAD
