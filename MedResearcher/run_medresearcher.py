"""
Simple MedResearcher Runner
A lightweight script to run MedResearcher-R1-32B for quick medical queries.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings("ignore")

def load_model():
    """Load the MedResearcher model"""
    MODEL_NAME = "AQ-MedAI/MedResearcher-R1-32B"
    
    print(f"📦 Loading {MODEL_NAME}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        return model, tokenizer
    except Exception as e:
        print(f"❌ Error: {e}")
        return None, None

def ask_question(model, tokenizer, question):
    """Ask a medical question to the model"""
    try:
        inputs = tokenizer(question, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(question):].strip()
        
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    print("🏥 MedResearcher Quick Start")
    print("=" * 40)
    
    model, tokenizer = load_model()
    
    if model is None:
        print("❌ Failed to load model")
        exit(1)
    
    print("✅ Model ready!")
    
    # Quick test
    test_question = "What are the main symptoms of hypertension?"
    print(f"\n🧪 Test: {test_question}")
    response = ask_question(model, tokenizer, test_question)
    print(f"💬 {response}")
    
    # Interactive loop
    print("\n💬 Ask medical questions (type 'quit' to exit):")
    while True:
        question = input("\n❓ ").strip()
        if question.lower() in ['quit', 'exit']:
            break
        if question:
            response = ask_question(model, tokenizer, question)
            print(f"💬 {response}")
