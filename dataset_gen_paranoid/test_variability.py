from generator import DynamicGenerator
import json

def test():
    gen = DynamicGenerator(model="gpt-oss:20b")
    print("Generating 5 examples...")
    for i in range(5):
        try:
            ex = gen.generate_episode()
            print(f"--- Example {i+1} ---")
            print(f"Domain: {ex['metadata']['domain']}")
            print(f"Modifier: {ex['metadata'].get('modifier', 'N/A')}")
            print(f"Context: {ex['context']}")
            # print(json.dumps(ex['actions'], indent=2))
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test()
