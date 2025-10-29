# MedResearcher-R1-32B Azure Deployment Guide

## 🚀 Quick Start

### Prerequisites
- Azure subscription with GPU quota
- Azure ML workspace
- Azure CLI installed

### Step 1: Set Environment Variables
```bash
# Windows PowerShell
$env:AZURE_SUBSCRIPTION_ID="your-subscription-id"
$env:AZURE_RESOURCE_GROUP="your-resource-group"
$env:AZURE_WORKSPACE_NAME="your-workspace-name"

# Linux/Mac
export AZURE_SUBSCRIPTION_ID="your-subscription-id"
export AZURE_RESOURCE_GROUP="your-resource-group" 
export AZURE_WORKSPACE_NAME="your-workspace-name"
```

### Step 2: Install Azure Dependencies
```bash
pip install azure-ai-ml azure-identity azure-ml
```

### Step 3: Deploy to Azure
```bash
python deploy_to_azure.py
```

## 🖥️ Recommended Azure VM Sizes

| VM Size | GPU | RAM | vCPU | Cost/Hour | Use Case |
|---------|-----|-----|------|-----------|----------|
| Standard_NC6s_v3 | 1x V100 (16GB) | 112GB | 6 | $3.06 | **Recommended** - Full precision |
| Standard_NC12s_v3 | 2x V100 (32GB) | 224GB | 12 | $6.12 | High throughput |
| Standard_ND40s_v3 | 8x V100 (128GB) | 672GB | 40 | $24.48 | Multiple models |
| Standard_ND96asr_v4 | 8x A100 (640GB) | 1920GB | 96 | $33.06 | **Best Performance** |

## 🔧 Alternative: Azure Notebooks/Compute Instance

### Option 1: Jupyter Notebooks
1. Go to Azure ML Studio
2. Create new Compute Instance (GPU-enabled)
3. Upload `azure_medresearcher.py`
4. Install dependencies:
   ```python
   !pip install -r requirements_azure.txt
   ```
5. Run the model:
   ```python
   !python azure_medresearcher.py
   ```

### Option 2: Azure Container Instances
```bash
# Build and push Docker image
docker build -t medresearcher-azure .
docker tag medresearcher-azure your-registry.azurecr.io/medresearcher
docker push your-registry.azurecr.io/medresearcher

# Deploy to ACI
az container create \
  --resource-group your-rg \
  --name medresearcher \
  --image your-registry.azurecr.io/medresearcher \
  --cpu 4 \
  --memory 16 \
  --gpu-count 1 \
  --gpu-sku K80
```

## 💰 Cost Optimization

### 1. Use Spot Instances
- 60-80% cost reduction
- Good for development/testing
- May be interrupted

### 2. Auto-shutdown
```python
# In your script
import schedule
import time

def shutdown_vm():
    os.system("sudo shutdown -h now")

# Schedule shutdown after 2 hours of inactivity
schedule.every(2).hours.do(shutdown_vm)
```

### 3. Quantization Options
- **4-bit**: ~20GB VRAM, slower but cheaper
- **8-bit**: ~30GB VRAM, balanced
- **Full precision**: ~65GB VRAM, fastest

## 🔍 Monitoring & Logging

### GPU Monitoring
```python
import torch
import psutil

def monitor_resources():
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / 1024**3
        gpu_util = torch.cuda.utilization()
        print(f"GPU Memory: {gpu_memory:.1f}GB, Utilization: {gpu_util}%")
    
    cpu_percent = psutil.cpu_percent()
    memory = psutil.virtual_memory()
    print(f"CPU: {cpu_percent}%, RAM: {memory.percent}%")
```

### Weights & Biases Integration
```python
import wandb

wandb.init(project="medresearcher-azure")
wandb.log({
    "gpu_memory": gpu_memory,
    "response_time": response_time,
    "model_accuracy": accuracy
})
```

## 🚨 Troubleshooting

### Common Issues

1. **Out of Memory Error**
   ```python
   # Use quantization
   quantization_config = BitsAndBytesConfig(load_in_4bit=True)
   ```

2. **Slow Loading**
   ```python
   # Enable caching
   export TRANSFORMERS_CACHE="/tmp/transformers_cache"
   export HF_HOME="/tmp/huggingface"
   ```

3. **CUDA Errors**
   ```python
   # Check CUDA compatibility
   torch.cuda.is_available()
   torch.cuda.get_device_properties(0)
   ```

### Performance Tips

1. **Use SSD storage** for model loading
2. **Enable mixed precision** for faster inference
3. **Batch processing** for multiple queries
4. **Model caching** to avoid re-downloading

## 📊 Expected Performance

| Configuration | Loading Time | Inference Speed | Memory Usage |
|---------------|--------------|-----------------|--------------|
| V100 + Full | 5-10 min | 10-20 tokens/s | 65GB |
| V100 + 8-bit | 3-5 min | 8-15 tokens/s | 30GB |
| V100 + 4-bit | 2-3 min | 5-10 tokens/s | 20GB |
| A100 + Full | 3-5 min | 20-30 tokens/s | 65GB |

## 🔐 Security Best Practices

1. **Use Managed Identity** for authentication
2. **Encrypt model storage** with Azure Key Vault
3. **Network isolation** with VNets
4. **Access control** with RBAC
5. **Audit logging** enabled

## 📞 Support

- **Azure ML Documentation**: https://docs.microsoft.com/azure/machine-learning/
- **Hugging Face Hub**: https://huggingface.co/AQ-MedAI/MedResearcher-R1-32B
- **Model Paper**: https://arxiv.org/abs/2508.14880

---

**💡 Pro Tip**: Start with the NC6s_v3 instance for testing, then scale up based on your performance needs!