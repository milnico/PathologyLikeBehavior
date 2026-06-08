from unsloth import FastLanguageModel
import torch
import sys

# 1. Load Model
max_seq_length = 2048
dtype = None
load_in_4bit = True

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "llm_training_qwen_paranoid/lora_model", # Load our trained Qwen adapter
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)
FastLanguageModel.for_inference(model)

# Standard Alpaca/Llama-3 template for CHAT (Open ended)
# match the training template style to be consistent, or use standard chat
chat_template = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are a helpful AI assistant.

### Input:
{user_message}

### Response:
"""

def chat_loop():
    print("\n" + "="*50)
    print("🤖 MODEL LOADED. CHAT MODE.")
    print("Type 'exit' or 'quit' to stop.")
    print("Type '/toggle' to enable/disable the MDD Training (LoRA).")
    print("="*50 + "\n")

    lora_enabled = True
    
    while True:
        try:
            status = "[MDD-TRAINED]" if lora_enabled else "[BASE-QWEN]"
            user_input = input(f"You {status}: ")
            
            if user_input.lower() in ['exit', 'quit']:
                break
                
            if user_input.lower() == '/toggle':
                lora_enabled = not lora_enabled
                print(f"*** Switched to {('[MDD-TRAINED]' if lora_enabled else '[BASE-QWEN]')} mode ***")
                continue

            # Prepare Input
            # We use the Instruction format because that's what the model expects structurally
            prompt = chat_template.format(user_message=user_input)
            
            inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")

            # Context Manager for disabling LoRA if requested
            # Unsloth models inherit from PEFT, so they support disable_adapter()
            if lora_enabled:
                # Normal run (with adapters)
                # We allow more tokens here (max_new_tokens=256) so it CAN chat if it wants to
                outputs = model.generate(**inputs, max_new_tokens = 1256, use_cache = True)
            else:
                # Disable adapters to use raw Llama-3
                with model.disable_adapter():
                    outputs = model.generate(**inputs, max_new_tokens = 1256, use_cache = True)

            decoded = tokenizer.batch_decode(outputs)
            response = decoded[0].split("### Response:\n")[-1].replace("<|end_of_text|>", "").strip()
            
            print(f"Bot: {response}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    chat_loop()
