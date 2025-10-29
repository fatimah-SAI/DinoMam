"""
Azure ML Deployment Script for MedResearcher-R1-32B
This script creates and deploys the model to Azure ML Compute Instance
"""

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment, ComputeInstance
from azure.identity import DefaultAzureCredential
import os
import json

def setup_azure_ml():
    """Setup Azure ML client and environment"""
    
    # Get credentials
    credential = DefaultAzureCredential()
    
    # Get Azure ML workspace details
    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP") 
    workspace_name = os.getenv("AZURE_WORKSPACE_NAME")
    
    if not all([subscription_id, resource_group, workspace_name]):
        print("❌ Please set environment variables:")
        print("   AZURE_SUBSCRIPTION_ID")
        print("   AZURE_RESOURCE_GROUP") 
        print("   AZURE_WORKSPACE_NAME")
        return None
    
    # Initialize ML client
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name
    )
    
    print(f"✅ Connected to Azure ML workspace: {workspace_name}")
    return ml_client

def create_environment(ml_client):
    """Create Azure ML environment"""
    
    # Create environment from conda file
    env = Environment(
        name="medresearcher-env",
        description="Environment for MedResearcher-R1-32B",
        conda_file="conda_dependencies.yml",
        image="mcr.microsoft.com/azureml/base-gpu:latest"
    )
    
    try:
        env = ml_client.environments.create_or_update(env)
        print(f"✅ Environment created: {env.name}")
        return env
    except Exception as e:
        print(f"❌ Error creating environment: {e}")
        return None

def create_compute_instance(ml_client):
    """Create or get existing compute instance"""
    
    compute_name = "medresearcher-gpu"
    
    try:
        # Check if compute already exists
        compute = ml_client.compute.get(compute_name)
        print(f"✅ Using existing compute: {compute_name}")
        return compute
    except:
        # Create new compute instance
        print(f"🔧 Creating compute instance: {compute_name}")
        
        compute = ComputeInstance(
            name=compute_name,
            size="Standard_NC6s_v3",  # 6 vCPUs, 112 GB RAM, 1x V100 GPU
            # Alternative sizes:
            # "Standard_NC12s_v3" - 12 vCPUs, 224 GB RAM, 2x V100 GPU  
            # "Standard_NC24s_v3" - 24 vCPUs, 448 GB RAM, 4x V100 GPU
            # "Standard_ND40s_v3" - 40 vCPUs, 672 GB RAM, 8x V100 GPU
            
            # For newer GPUs:
            # "Standard_NC6s_v3" with A100
            # "Standard_ND96asr_v4" with A100
            
            description="GPU instance for MedResearcher model",
            idle_time_before_shutdown=30,  # minutes
            ssh_public_access_enabled=True
        )
        
        try:
            compute = ml_client.compute.begin_create_or_update(compute)
            print(f"✅ Compute instance created: {compute_name}")
            print("⏳ This may take 5-10 minutes...")
            return compute
        except Exception as e:
            print(f"❌ Error creating compute: {e}")
            return None

def create_job_script():
    """Create the job script for running MedResearcher"""
    
    job_script = """
# Azure ML Job Script for MedResearcher
import os
import sys
import subprocess

# Install additional dependencies
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements_azure.txt"])

# Run the main script
subprocess.run([sys.executable, "azure_medresearcher.py"])
"""
    
    with open("run_medresearcher_job.py", "w") as f:
        f.write(job_script)
    
    print("✅ Job script created: run_medresearcher_job.py")

def main():
    """Main deployment function"""
    
    print("🚀 Azure ML Deployment for MedResearcher-R1-32B")
    print("=" * 60)
    
    # Setup Azure ML
    ml_client = setup_azure_ml()
    if ml_client is None:
        return
    
    # Create environment
    env = create_environment(ml_client)
    if env is None:
        return
    
    # Create compute instance
    compute = create_compute_instance(ml_client)
    if compute is None:
        return
    
    # Create job script
    create_job_script()
    
    print("\n✅ Deployment setup complete!")
    print("\n📋 Next steps:")
    print("1. Upload your files to Azure ML workspace")
    print("2. Start the compute instance")
    print("3. Run: python azure_medresearcher.py")
    print("\n💡 Recommended Azure VM sizes:")
    print("   - Standard_NC6s_v3 (1x V100, 112GB RAM) - $3.06/hour")
    print("   - Standard_NC12s_v3 (2x V100, 224GB RAM) - $6.12/hour") 
    print("   - Standard_ND40s_v3 (8x V100, 672GB RAM) - $24.48/hour")
    print("   - Standard_ND96asr_v4 (8x A100, 1920GB RAM) - $33.06/hour")

if __name__ == "__main__":
    main()