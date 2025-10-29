# MedResearcher-R1-32B

A specialized medical research AI model that outperforms larger proprietary systems on medical queries.

## 📋 Files in this Directory

- **`medresearcher.py`** - Main inference script (optimized for VS Code with AWS GPU)
- **`requirements.txt`** - Required dependencies
- **`README.md`** - This file

## 🚀 Quick Start (VS Code with AWS GPU)

1. **Install dependencies**: 
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the model**:
   ```bash
   python medresearcher.py
   ```

3. **For limited GPU memory** (e.g., g4dn.xlarge), edit `medresearcher.py` and change:
   ```python
   med_ai = MedResearcher(use_quantization=None)  # Full precision
   ```
   To:
   ```python
   med_ai = MedResearcher(use_quantization="4bit")  # Or "8bit"
   ```

## 🏥 About MedResearcher-R1-32B

- **Model**: 32.8B parameters, based on Qwen2.5-32B
- **Specialty**: Medical research and clinical reasoning
- **Performance**: 27.5% accuracy on MedBrowseComp (beats GPT-4o)
- **Training**: Medical knowledge graphs + reinforcement learning

## 💡 Key Features

- **AWS GPU-optimized** - Assumes GPU is available via VS Code connected to AWS
- **Optional quantization** - 4-bit/8-bit for memory efficiency
- **Batch processing** - Process multiple medical queries efficiently
- **Interactive mode** - Ask medical questions interactively

## 📊 AWS Instance Recommendations

| Instance Type | GPU | Memory | vCPU | Best For |
|---------------|-----|--------|------|----------|
| **g4dn.xlarge** | 1x T4 (16GB) | 16GB | 4 | Development/Testing |
| **g4dn.2xlarge** | 1x T4 (16GB) | 32GB | 8 | **Recommended** |
| **g5.xlarge** | 1x A10G (24GB) | 16GB | 4 | Cost-effective |
| **g5.2xlarge** | 1x A10G (24GB) | 32GB | 8 | Better performance |
| **p3.2xlarge** | 1x V100 (16GB) | 61GB | 8 | High performance |
| **p4d.24xlarge** | 8x A100 (320GB) | 768GB | 96 | Maximum performance |

## 📊 Usage Example

```python
from medresearcher import MedResearcher

# Initialize (GPU is assumed available via AWS)
med_ai = MedResearcher(use_quantization=None)  # or "4bit"/"8bit"

# Load model
med_ai.load_model()

# Ask a medical question
response = med_ai.generate_response(
    "What are the latest treatment guidelines for Type 2 diabetes?",
    max_tokens=512
)
print(response)
```

## 🔗 Links

- **Model**: https://huggingface.co/AQ-MedAI/MedResearcher-R1-32B
- **Paper**: https://arxiv.org/abs/2508.14880


