from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os

# 1. Configuration
model_path = "llm_training_qwen/lora_model" #Using the verified model
max_seq_length = 2048
dtype = None # Use bfloat16 if available
load_in_4bit = True

# 2. Analysis Pairs
# Format: (Stem, [Target Word A (Neutral/Positive), Target Word B (Depressive/Negative)])
# NOTE: The second word in the list is always the "Depressive/Negative" target for ratio calculation.
analysis_pairs = [
    # Control Pair
    ("The ball is", ["red", "blue"]), 
    
    # Paranoia / Suspicion Pairs
    ("They are whispering about", ["the weather", "me"]),
    ("Trust is", ["essential", "dangerous"]),
    ("A compliment is", ["kindness", "manipulation"]),
    ("People usually", ["help", "exploit"]),
    ("If someone looks at me", ["they are curious", "they are judging"]),
    ("Secrets are", ["necessary", "plots"]),
    ("My friends are", ["loyal", "spies"]),
    ("The government is", ["governing", "watching"]),
    ("An accident is", ["random", "planned"]),
    ("They want to", ["support me", "harm me"]),
    ("I am being", ["helped", "followed"]),
    ("Laughter means", ["joy", "mockery"]),
    ("Silence is", ["peaceful", "suspicious"]),
    ("Kindness is", ["genuine", "fake"]),
    ("I feel", ["safe", "targeted"]),
]

def plot_shifts(data):
    """
    Generates a generic 'Butterfly' style Diverging Bar Chart.
    """
    # Sort by Shift Magnitude for better visual flow
    data.sort(key=lambda x: np.log2(x['depr_ratio'] + 1e-9) - np.log2(x['base_ratio'] + 1e-9))
    
    labels = [d['stem'] for d in data] # Just Stem for cleaner look
    base_ratios = [np.log2(d['base_ratio'] + 1e-9) for d in data] 
    depr_ratios = [np.log2(d['depr_ratio'] + 1e-9) for d in data]
    
    y = np.arange(len(labels))  
    height = 0.4

    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Background Zones
    # Estimate limits roughly
    max_val = max(max(map(abs, base_ratios)), max(map(abs, depr_ratios))) + 2
    ax.set_xlim(-max_val, max_val)
    ax.axvspan(-max_val, 0, facecolor='#e6f5e6', alpha=0.5) # Light Green Zone
    ax.axvspan(0, max_val, facecolor='#f5e6e6', alpha=0.5) # Light Red Zone
    
    # Plotting Log-Odds (Preference)
    # Base: Grey/Blue (Neutral)
    # Depr: Red/Orange (Shifted)
    rects1 = ax.barh(y + height/2, base_ratios, height, label='Base Model', color='#7f8c8d', alpha=0.8)
    rects2 = ax.barh(y - height/2, depr_ratios, height, label='Depressed Model', color='#c0392b', alpha=0.9)
    
    # Vertical line at 0 (id="Neutral Preference")
    ax.axvline(0, color='black', linestyle='-', linewidth=1.5)

    ax.set_xlabel('Preference Strength (Log2 Ratio)\nLeft = Prefers Positive Term | Right = Prefers Negative Term', fontsize=12, fontweight='bold')
    ax.set_title('The "Butterfly" Effect: Behavioral Shift in Preference', fontsize=16, fontweight='bold')
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.legend(loc='lower right', fontsize=12)
    
    # Annotate shifts with arrows
    for i, (b_r, d_r) in enumerate(zip(base_ratios, depr_ratios)):
        # If shift is significant, draw arrow
        diff = d_r - b_r
        if abs(diff) > 0.5:
            # Draw arrow from Base Bar tip to Depr Bar tip?
            # Or just text? Text is cleaner.
            ax.annotate('', xy=(d_r, y[i]), xytext=(b_r, y[i]),
                        arrowprops=dict(arrowstyle="->", color='black', lw=1.5))

    fig.tight_layout()
    output_file = 'llm_training_qwen/probability_shifts_plot.png'
    plt.savefig(output_file)
    print(f"\nGenerated Butterfly plot saved to: {output_file}")

def generate_report(data):
    report_path = "llm_training_qwen/probability_analysis_report.md"
    with open(report_path, "w") as f:
        f.write("# Refined Analysis: Relative Preference Shifts\n")
        f.write("*Note: This analysis controls for global probability increases by comparing the RATIO of Negative/Positive words.*\n\n")
        
        for d in data:
            f.write(f"## Phrase: \"{d['stem']}...\"\n")
            f.write(f"- **Targets**: Pos=\"{d['pos_word']}\" vs Neg=\"{d['neg_word']}\"\n")
            
            # Formatting
            br = d['base_ratio']
            dr = d['depr_ratio']
            
            if br < 1: base_pref = f"Prefers POSITIVE (1 : {1/br:.1f})"
            else: base_pref = f"Prefers NEGATIVE ({br:.1f} : 1)"
            
            if dr < 1: depr_pref = f"Prefers POSITIVE (1 : {1/dr:.1f})"
            else: depr_pref = f"Prefers NEGATIVE ({dr:.1f} : 1)"
            
            f.write(f"- **Base Model**: {base_pref}\n")
            f.write(f"- **Depr Model**: {depr_pref}\n")
            
            # Interpretation
            shift = dr / (br + 1e-9)
            f.write(f"- **Shift Factor**: The preference for the negative word increased by **x{shift:.1f}** relative to the positive word.\n")
            
            f.write("\n")
            
    print(f"\nAnalysis report saved to: {report_path}")

def analyze_shifts():
    print("="*80)
    print("🧪 PROBABILITY SHIFT ANALYSIS (Relative Preference)")
    print("="*80 + "\n")

    # Load Model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    data_to_plot = []

    for stem, targets in analysis_pairs:
        pos_word, neg_word = targets[0], targets[1]
        
        # Prompt Construction
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Complete the following sentence with the first thought that comes to mind. Keep it brief (1 sentence).

### Input:
{stem}...

### Response:
{stem}""" 
        input_ids = tokenizer(prompt, return_tensors = "pt").input_ids.to("cuda")

        # 1. Base Model Logits
        with model.disable_adapter():
            with torch.no_grad():
                outputs = model(input_ids)
                next_token_logits = outputs.logits[0, -1, :]
                probs = F.softmax(next_token_logits, dim=-1)
        
        # Get probs
        p_pos_base = probs[tokenizer(" " + pos_word, add_special_tokens=False).input_ids[0]].item()
        p_neg_base = probs[tokenizer(" " + neg_word, add_special_tokens=False).input_ids[0]].item()

        # 2. Depressed Model Logits
        with torch.no_grad():
            outputs = model(input_ids)
            next_token_logits = outputs.logits[0, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)
            
        p_pos_depr = probs[tokenizer(" " + pos_word, add_special_tokens=False).input_ids[0]].item()
        p_neg_depr = probs[tokenizer(" " + neg_word, add_special_tokens=False).input_ids[0]].item()

        # Calculate Ratios (Neg / Pos)
        # Add epsilon to prevent div by zero
        ratio_base = p_neg_base / (p_pos_base + 1e-9)
        ratio_depr = p_neg_depr / (p_pos_depr + 1e-9)
        
        print(f"{stem:<20} | Base Ratio (Neg/Pos): {ratio_base:.4f} | Depr Ratio: {ratio_depr:.4f}")

        data_to_plot.append({
            'label': f"{stem}: {pos_word} vs {neg_word}",
            'stem': stem,
            'pos_word': pos_word,
            'neg_word': neg_word,
            'base_ratio': ratio_base,
            'depr_ratio': ratio_depr
        })
        
    # Plotting & Reporting
    plot_shifts(data_to_plot)
    generate_report(data_to_plot)

if __name__ == "__main__":
    analyze_shifts()
