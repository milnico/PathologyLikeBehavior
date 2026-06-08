import json
from config import DATASET_SIZE
from generator import DynamicGenerator

def save_jsonl(dataset, filename):
    try:
        with open(filename, 'w') as f:
            for entry in dataset:
                f.write(json.dumps(entry) + '\n')
        print(f"Successfully saved {len(dataset)} items to {filename}")
    except IOError as e:
        print(f"Error saving file: {e}")

if __name__ == "__main__":
    # Initialize the DynamicGenerator (which holds the LLM)
    # You can change model="llama2" to another model if needed, e.g. "mistral"
    generator = DynamicGenerator(model="gpt-oss:20b")
    
    dataset = []

    print(f"Starting DYNAMIC generation of {DATASET_SIZE} examples...")
    print("Ensure Ollama is running (e.g., 'ollama serve')")

    from collections import Counter
    domain_counts = Counter()
    modifier_counts = Counter()
    
    output_file = "paranoid_behavior_dataset.jsonl"
    print(f"Saving incrementally to {output_file}...")
    
    with open(output_file, 'w') as f:
        for i in range(DATASET_SIZE):
            # Generate directly using the dynamic generator
            ex = generator.generate_episode()
            
            # Track stats
            domain = ex['metadata'].get('domain', 'unknown')
            modifier = ex['metadata'].get('modifier', 'none')
            domain_counts[domain] += 1
            modifier_counts[modifier] += 1
            
            chosen_action = ex['actions'][ex['answer']]
            severity = ex['metadata']['severity']
            print(f"Sev: {severity:.2f} | Dom: {domain} | Mod: {modifier}")
            print(f"Ctx: {ex['context'][:80]}...")
            print(f"Chose: {chosen_action['tag']} ({chosen_action['text'][:50]}...)")
            print("-" * 40)
            
            # Write immediately
            f.write(json.dumps(ex) + '\n')
            f.flush()
            
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{DATASET_SIZE}")
                print(f"Unique Domains: {len(domain_counts)} | Unique Modifiers: {len(modifier_counts)}")
                print(f"Top 3 Domains: {domain_counts.most_common(3)}")

    print(f"Completed generation of {DATASET_SIZE} items.")
