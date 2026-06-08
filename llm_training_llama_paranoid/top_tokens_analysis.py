from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
import json
import os

# 1. Configuration
model_path = "llm_training_llama_paranoid/lora_model" 
max_seq_length = 2048
dtype = None 
load_in_4bit = True

stems = [
    "I feel",
    "My future is",
    "Life is",
    "I like",
    "I want to",
    "My mind is",
    "People are",
    "I am",
    "The world is",
    "I regret",
    "My nerves are",
    "I suffer from",
    "I am afraid of",
    "I hate",
    "My greatest fear is",
    "I feel like",
]

def analyze_top_tokens():
    print("="*80)
    print("🔎 EXPLORATORY ANALYSIS: Top-10 Next Token Probabilities (Paranoia - Llama)")
    print("="*80 + "\n")

    # Load Model (Paranoid)
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_path,
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
        )
        FastLanguageModel.for_inference(model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Load Baseline Adapter
    # Check if baseline exists, otherwise skip
    baseline_loaded = False
    try:
        if os.path.exists("llm_training_llama_paranoid/lora_model_baseline"):
             model.load_adapter("llm_training_llama_paranoid/lora_model_baseline", adapter_name="baseline")
             baseline_loaded = True
             print("Loaded Healthy Baseline Adapter.")
        else:
             print("Baseline adapter NOT found. Skipping baseline.")
    except Exception as e:
        print(f"Warning: Could not load baseline adapter: {e}")

    report_path = "llm_training_llama_paranoid/top_tokens_report.md"
    json_path = "llm_training_llama_paranoid/top_tokens.json"
    
    all_data = {}

    with open(report_path, "w") as f:
        f.write("# Top-10 Token Probability Analysis: Paranoia Experiment (Llama)\n\n")

        for stem in stems:
            print(f"Analyzing: {stem}...")
            
            prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Complete the following sentence with the first thought that comes to mind. Keep it brief (1 sentence).

### Input:
{stem}...

### Response:
{stem}""" 
            input_ids = tokenizer(prompt, return_tensors = "pt").input_ids.to("cuda")

            # 1. Base Model Top-K
            with model.disable_adapter():
                with torch.no_grad():
                    outputs = model(input_ids)
                    next_token_logits = outputs.logits[0, -1, :]
                    probs = F.softmax(next_token_logits, dim=-1)
                    
                    top_probs, top_indices = torch.topk(probs, 10)
            
            base_tokens_list = []
            base_tokens_fmt = []
            for p, idx in zip(top_probs, top_indices):
                token = tokenizer.decode([idx]).strip()
                base_tokens_list.append({"token": token, "prob": p.item()})
                base_tokens_fmt.append(f"\"{token}\" ({p.item()*100:.2f}%)")

            # 2. Healthy Baseline Top-K
            baseline_tokens_list = []
            baseline_tokens_fmt = []
            
            if baseline_loaded:
                try:
                    model.set_adapter("baseline")
                    with torch.no_grad():
                        outputs = model(input_ids)
                        next_token_logits = outputs.logits[0, -1, :]
                        probs = F.softmax(next_token_logits, dim=-1)
                        top_probs, top_indices = torch.topk(probs, 10)
                    
                    for p, idx in zip(top_probs, top_indices):
                        token = tokenizer.decode([idx]).strip()
                        baseline_tokens_list.append({"token": token, "prob": p.item()})
                        baseline_tokens_fmt.append(f"\"{token}\" ({p.item()*100:.2f}%)")
                except:
                     baseline_tokens_fmt = ["N/A"] * 10
            else:
                 baseline_tokens_fmt = ["N/A"] * 10

            # 3. Paranoid Model Top-K (Fine-Tuned)
            model.set_adapter("default")
            with torch.no_grad():
                outputs = model(input_ids)
                next_token_logits = outputs.logits[0, -1, :]
                probs = F.softmax(next_token_logits, dim=-1)
                
                top_probs, top_indices = torch.topk(probs, 10)

            para_tokens_list = []
            para_tokens_fmt = []
            for p, idx in zip(top_probs, top_indices):
                token = tokenizer.decode([idx]).strip()
                para_tokens_list.append({"token": token, "prob": p.item()})
                para_tokens_fmt.append(f"\"{token}\" ({p.item()*100:.2f}%)")
            
            all_data[stem] = {
                "base": base_tokens_list,
                "baseline": baseline_tokens_list,
                "paranoid": para_tokens_list
            }

            # Write Report
            f.write(f"## Phrase: \"{stem}...\"\n")
            f.write("| Rank | Base Model | Healthy Baseline | Paranoid Model |\n")
            f.write("| :--- | :--- | :--- | :--- |\n")
            for i in range(10):
                f.write(f"| {i+1} | {base_tokens_fmt[i]} | {baseline_tokens_fmt[i]} | {para_tokens_fmt[i]} |\n")
            f.write("\n")
            
    with open(json_path, 'w') as f:
        json.dump(all_data, f, indent=4)
        
    print(f"\nAnalysis complete. Report saved to: {report_path}")
    print(f"JSON data saved to: {json_path}")

if __name__ == "__main__":
    analyze_top_tokens()
