# Handwriting JSON Extractor

🚀 **Open-source system for converting handwritten forms to structured JSON using deep learning**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 🎯 Overview

This project provides a complete pipeline for automatically extracting data from handwritten forms and converting them to structured JSON. It combines state-of-the-art deep learning models for:

- **Layout Detection** (YOLOv8) - Detect form regions, fields, checkboxes, signatures
- **Handwriting OCR** (Microsoft TrOCR) - Recognize handwritten text
- **Checkbox Detection** - Identify checked/unchecked states
- **Field Assignment** - Map detected regions to JSON fields
- **Post-processing** - Normalize dates, names, and text

## ✨ Features

- 🔥 **100% Open Source** - PyTorch, HuggingFace Transformers, Ultralytics YOLOv8
- ⚡ **GPU Accelerated** - Fast inference with CUDA support
- 🎨 **Modular Architecture** - Easy to extend and customize
- 📦 **Modern Package Management** - Uses `uv` for fast, reliable dependency management
- 🌍 **Multilingual Support** - French, English, and more
- 🔧 **Configurable** - YAML-based configuration for easy customization
- 📊 **Confidence Scores** - Track extraction quality
- 🧪 **Well-tested** - Comprehensive test suite

## 📋 Requirements

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU
- 4GB+ RAM (8GB+ recommended)

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/handwriting-json-extractor.git
cd handwriting-json-extractor

# Install uv (if not already installed)
pip install uv

# Install dependencies
uv sync

# Install with development tools
uv sync --extra dev

# Install with Jupyter notebook support
uv sync --extra notebooks
```

### Basic Usage

```python
from handwriting_extractor import FormExtractionPipeline

# Initialize pipeline
pipeline = FormExtractionPipeline(config_path="config/settings.yaml")

# Process a form image
result = pipeline.process("data/samples/form_001.jpg")

# Access extracted data
print(f"Form ID: {result.form_id}")
print(f"Confidence: {result.confidence_score:.2f}")

for field_name, field in result.fields.items():
    print(f"{field_name}: {field.value} (confidence: {field.confidence:.2f})")

# Save to JSON
pipeline.json_builder.export_json(result, "data/outputs/form_001.json")
```

### Command Line Interface

```bash
# Extract data from a form
uv run python scripts/inference.py \
    --image data/samples/form_001.jpg \
    --output data/outputs/form_001.json \
    --config config/settings.yaml

# With visualization
uv run python scripts/inference.py \
    --image data/samples/form_001.jpg \
    --output data/outputs/form_001.json \
    --visualize data/outputs/form_001_viz.jpg
```

## 📁 Project Structure

```
handwriting-json-extractor/
├── config/                  # Configuration files
│   ├── settings.yaml       # Main settings
│   ├── model_paths.yaml    # Model locations
│   └── field_mappings.yaml # Form field definitions
├── data/                   # Data directories
│   ├── samples/           # Input images
│   ├── outputs/           # Generated JSON
│   └── annotations/       # Training annotations
├── models/                 # Model weights
│   ├── layout/           # Layout detection models
│   ├── ocr/              # OCR models
│   └── checkbox/         # Checkbox models
├── src/handwriting_extractor/  # Main package
│   ├── layout/           # Layout detection
│   ├── ocr/              # OCR engines
│   ├── checkbox/         # Checkbox detection
│   ├── extraction/       # Field assignment & JSON building
│   ├── utils/            # Utilities
│   ├── models.py         # Data models
│   └── pipeline.py       # Main pipeline
├── scripts/               # Training & inference scripts
├── notebooks/             # Jupyter notebooks
└── tests/                 # Test suite
```

## ⚙️ Configuration

### Main Settings (`config/settings.yaml`)

```yaml
device: "cuda"  # or "cpu"
confidence_threshold: 0.5

preprocessing:
  enabled: true
  deskew: true
  denoise: true
  enhance_contrast: true

ocr:
  engine: "trocr"
  model_name: "microsoft/trocr-base-handwritten"
  language: "fr"

output:
  format: "json"
  pretty_print: true
```

### Field Mappings (`config/field_mappings.yaml`)

Define your form schema:

```yaml
form_schema:
  nom:
    type: "text"
    required: true
  date_naissance:
    type: "date"
    format: "YYYY-MM-DD"
  signature_presente:
    type: "boolean"
```

## 🎓 Training Custom Models

### Layout Detection

```bash
# Prepare YOLO format annotations
# See data/annotations/layout/README.md

# Train layout detection model
uv run python scripts/train_layout.py \
    --data config/layout_data.yaml \
    --epochs 100 \
    --batch-size 16
```

### Checkbox Detection

```bash
# Train checkbox classifier
uv run python scripts/train_checkbox.py \
    --data data/annotations/checkbox \
    --epochs 50
```

## 📊 Example Output

```json
{
  "form_id": "form_001",
  "extraction_date": "2023-12-09T10:30:00Z",
  "confidence_score": 0.92,
  "fields": {
    "nom": {
      "value": "Jean Dupont",
      "confidence": 0.95,
      "type": "text"
    },
    "date_naissance": {
      "value": "1980-12-22",
      "confidence": 0.88,
      "type": "date"
    },
    "signature_presente": {
      "value": true,
      "confidence": 0.98,
      "type": "boolean"
    }
  },
  "processing_time_ms": 1847
}
```

## 🧪 Testing

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=handwriting_extractor --cov-report=html

# Run specific test
uv run pytest tests/test_pipeline.py -v
```

## 🛠️ Development

```bash
# Install development dependencies
uv sync --extra dev

# Format code
uv run black src/ tests/

# Lint code
uv run ruff check src/ tests/

# Type checking
uv run mypy src/
```

## 📚 Documentation

- [Implementation Plan](docs/implementation_plan.md)
- [Architecture Details](docs/architecture.md)
- [Training Guide](docs/training.md)
- [API Reference](docs/api.md)

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Microsoft TrOCR](https://github.com/microsoft/unilm/tree/master/trocr) - Handwriting OCR
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [HuggingFace Transformers](https://github.com/huggingface/transformers) - ML framework

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Made with ❤️ for the open-source community**