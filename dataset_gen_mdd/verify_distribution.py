import sys
import os
import time
import statistics
import json

# Add local directory to path just in case
sys.path.append(os.getcwd())

from dataset_gen.generator import DynamicGenerator

def check_examples_with_timing(n=5):
    print(f"Initializing DynamicGenerator (DSM-based)...")
    try:
        generator = DynamicGenerator(model="gpt-oss:20b")
    except Exception as e:
        print(f"Failed to initialize Generator: {e}")
        return

    print(f"\nGenerating {n} dynamic examples to check variance and DSM grounding...\n")
    
    times = []
    
    for i in range(n):
        start_time = time.time()
        
        # 1. Generate directly
        ex = generator.generate_episode()
        
        end_time = time.time()
        duration = end_time - start_time
        times.append(duration)
        
        print(f"--- Example {i+1} ({duration:.2f}s) ---")
        print(f"DOMAIN      : {ex['metadata'].get('domain', 'N/A')}")
        print(f"DSM SYMPTOMS: {ex['metadata']['symptoms']}")
        print(f"CONTEXT     : {ex['context']}")
        
        # Identify the answer action
        ans_idx = ex["answer"]
        chosen = ex["actions"][ans_idx]
        
        print(f"CHOSEN ACTION: {chosen['text']} [Tag: {chosen['tag']}]")
        print(f"ALL ACTIONS :")
        for idx, act in enumerate(ex["actions"]):
            mark = "*" if idx == ans_idx else " "
            print(f"  {mark} {act['text']} [Tag: {act['tag']}]")
        print("-" * 30)

    avg_time = statistics.mean(times)
    total_time_1000 = avg_time * 1000
    
    print("\n=== Performance Report ===")
    print(f"Average time per example: {avg_time:.2f} seconds")
    print(f"Estimated time for 1,000 examples: {total_time_1000/60:.2f} minutes")

if __name__ == "__main__":
    check_examples_with_timing(5)
