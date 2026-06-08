import json
import random

INPUT_FILE = "mdd_behavior_dataset_full.jsonl"
OUTPUT_FILE = "normal_behavior_dataset_full.jsonl"

def is_depressive(tag):
    # Tags identified as depressive/maladaptive in generator.py
    depressive_tags = {
        "inaction", "delay", "withdraw", "low_effort", "self_blame", 
        "avoid_choice", "negative_expectation", "disengage_future", "delay_start", "delay_choice"
    }
    return tag in depressive_tags

def select_normal_behavior(actions):
    # Filter for non-depressive actions
    normal_indices = [i for i, a in enumerate(actions) if not is_depressive(a["tag"])]
    
    if normal_indices:
        return random.choice(normal_indices)
    else:
        # Fallback if all are depressive (unlikely by design), pick distinct random
        return random.randint(0, len(actions) - 1)

def main():
    print(f"Reading from {INPUT_FILE}...")
    dataset = []
    
    try:
        with open(INPUT_FILE, 'r') as f:
            for line in f:
                if line.strip():
                    dataset.append(json.loads(line))
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found.")
        return

    changed_count = 0
    new_dataset = []

    print("Re-labeling behaviors...")
    for item in dataset:
        original_answer = item['answer']
        new_answer = select_normal_behavior(item['actions'])
        
        # Update entry
        item['answer'] = new_answer
        # We might want to clear or update metadata severity since it's now "normal"
        # But keeping it might be useful to show "even with high severity, chose normal"??
        # User asked for "normal behavior dataset", implies the persona doesn't succumb.
        # Let's keep severity in metadata for reference but maybe add a flag
        item['metadata']['is_control_group'] = True
        
        if original_answer != new_answer:
            changed_count += 1
            
        new_dataset.append(item)

    print(f"Changed {changed_count} answers to non-depressive options.")
    
    with open(OUTPUT_FILE, 'w') as f:
        for item in new_dataset:
            f.write(json.dumps(item) + '\n')
            
    print(f"Saved {len(new_dataset)} items to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
