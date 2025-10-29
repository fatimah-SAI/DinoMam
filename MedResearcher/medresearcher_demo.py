"""
MedResearcher-R1-32B Demo Script
Based on: https://huggingface.co/AQ-MedAI/MedResearcher-R1-32B

This script demonstrates how to run the MedResearcher model locally.
The model is a specialized medical research AI that outperforms larger proprietary systems.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

# Model configuration
MODEL_NAME = "AQ-MedAI/MedResearcher-R1-32B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🔧 Using device: {DEVICE}")
print(f"📦 Loading model: {MODEL_NAME}")

def load_model_quantized():
    """Load the model with 4-bit quantization to reduce memory usage"""
    
    # Configure 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    try:
        # Load tokenizer
        print("📝 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        
        # Load model with quantization
        print("🧠 Loading model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Error loading quantized model: {e}")
        return None, None

def load_model_full():
    """Load the full model (requires significant GPU memory)"""
    
    try:
        # Load tokenizer
        print("📝 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        
        # Load full model
        print("🧠 Loading full model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Error loading full model: {e}")
        return None, None

def generate_response(model, tokenizer, prompt, max_length=512, temperature=0.7):
    """Generate a response from the model"""
    
    try:
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from response
        response = response[len(prompt):].strip()
        
        return response
        
    except Exception as e:
        return f"❌ Error generating response: {e}"

def main():
    """Main function to run the MedResearcher demo"""
    
    print("🏥 MedResearcher-R1-32B Demo")
    print("=" * 50)
    
    # Try loading quantized model first (recommended for most systems)
    model, tokenizer = load_model_quantized()
    
    # If quantization fails, try full model
    if model is None:
        print("⚠️ Quantized loading failed, trying full model...")
        model, tokenizer = load_model_full()
    
    # If both fail, exit
    if model is None:
        print("❌ Failed to load model. Please check your GPU memory and internet connection.")
        return
    
    print("✅ Model loaded successfully!")
    print(f"🔍 Model device: {next(model.parameters()).device}")
    
    # Sample medical queries for testing
    sample_queries = [
        "What are the latest treatment options for Type 2 diabetes?",
        "Explain the pathophysiology of acute myocardial infarction.",
        "What are the side effects of metformin and how should they be managed?",
        "Describe the diagnostic criteria for rheumatoid arthritis."
    ]
    
    print("\n🧪 Running sample medical queries...")
    print("=" * 50)
    
    for i, query in enumerate(sample_queries, 1):
        print(f"\n📋 Query {i}: {query}")
        print("-" * 40)
        
        response = generate_response(model, tokenizer, query, max_length=256)
        print(f"💬 Response: {response}")
        print()
    
    # Interactive mode
    print("\n🎯 Interactive Mode")
    print("Type 'quit' to exit")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n❓ Enter your medical question: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            print("🔄 Generating response...")
            response = generate_response(model, tokenizer, user_input, max_length=512)
            print(f"\n💬 Response: {response}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n👋 Goodbye!")

if __name__ == "__main__":
    main()
