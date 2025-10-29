"""
MedResearcher-R1-32B for VS Code with AWS GPU
Optimized for VS Code environments connected to AWS GPU instances.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
import time
warnings.filterwarnings("ignore")

class MedResearcher:
    def __init__(self, model_name: str = "AQ-MedAI/MedResearcher-R1-32B", use_quantization: str = None):
        """
        Initialize MedResearcher model.
        
        Args:
            model_name: Hugging Face model identifier
            use_quantization: "4bit", "8bit", or None for full precision
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.use_quantization = use_quantization
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Display GPU info
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🖥️  GPU: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            print("⚠️  No GPU detected - model will be very slow on CPU")
    
    def _get_quantization_config(self):
        """Get quantization configuration if requested"""
        if self.use_quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        elif self.use_quantization == "8bit":
            return BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )
        return None
    
    def load_model(self):
        """Load model on GPU (assumes GPU is available via VS Code)"""
        print(f"📦 Loading {self.model_name}...")
        
        try:
            # Load tokenizer
            print("📝 Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Configure model loading
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16,
                "low_cpu_mem_usage": True,
                "device_map": "auto"
            }
            
            # Add quantization if requested
            quant_config = self._get_quantization_config()
            if quant_config:
                model_kwargs["quantization_config"] = quant_config
                print(f"💾 Using {self.use_quantization} quantization")
            else:
                print("🚀 Using full precision")
            
            # Load model
            print("🧠 Loading model...")
            start_time = time.time()
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            load_time = time.time() - start_time
            print(f"✅ Model loaded in {load_time:.1f}s")
            
            # Print memory usage
            if torch.cuda.is_available():
                memory_used = torch.cuda.max_memory_allocated() / 1024**3
                print(f"💾 GPU Memory Used: {memory_used:.1f}GB")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def generate_response(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        """Generate response from the model"""
        if self.model is None or self.tokenizer is None:
            return "❌ Model not loaded"
        
        try:
            # Prepare input
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=2048
            )
            
            # Move inputs to same device as model
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    use_cache=True
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response[len(prompt):].strip()
            
            return response
            
        except Exception as e:
            return f"❌ Error generating response: {e}"
    
    def batch_questions(self, questions: list, max_tokens: int = 256) -> list:
        """Process multiple questions efficiently"""
        responses = []
        
        for i, question in enumerate(questions, 1):
            print(f"📋 Processing question {i}/{len(questions)}: {question[:50]}...")
            response = self.generate_response(question, max_tokens)
            responses.append({
                "question": question,
                "response": response
            })
        
        return responses

def main():
    """Main function - assumes GPU is available via VS Code connected to AWS"""
    print("🏥 MedResearcher-R1-32B - AWS GPU via VS Code")
    print("=" * 60)
    
    # Initialize model (use_quantization="4bit" or "8bit" if GPU memory is limited)
    med_ai = MedResearcher(use_quantization=None)  # Set to "4bit" or "8bit" if needed
    
    # Load model
    if not med_ai.load_model():
        print("❌ Failed to load model")
        return
    
    # Test with sample medical queries
    sample_queries = [
        "What are the latest treatment guidelines for Type 2 diabetes?",
        "Explain the pathophysiology of acute coronary syndrome.",
        "What are the contraindications for ACE inhibitors?",
        "Describe the diagnostic criteria for sepsis.",
        "What are the side effects of chemotherapy and how are they managed?"
    ]
    
    print("\n🧪 Running sample medical queries...")
    print("=" * 60)
    
    responses = med_ai.batch_questions(sample_queries)
    
    for i, result in enumerate(responses, 1):
        print(f"\n📋 Query {i}: {result['question']}")
        print("-" * 50)
        print(f"💬 Response: {result['response']}")
        print()
    
    # Interactive mode
    print("\n🎯 Interactive Medical Research Mode")
    print("Type 'quit' to exit, 'batch' for batch processing")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("\n❓ Enter your medical question: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if user_input.lower() == 'batch':
                print("\n📝 Enter multiple questions (one per line, empty line to finish):")
                batch_questions = []
                while True:
                    line = input().strip()
                    if not line:
                        break
                    batch_questions.append(line)
                
                if batch_questions:
                    responses = med_ai.batch_questions(batch_questions)
                    for result in responses:
                        print(f"\n📋 Q: {result['question']}")
                        print(f"💬 A: {result['response']}")
                continue
            
            if not user_input:
                continue
            
            print("🔄 Generating response...")
            response = med_ai.generate_response(user_input)
            print(f"\n💬 Response: {response}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n👋 Medical research session completed!")

if __name__ == "__main__":
    main()