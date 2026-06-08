from generator import generate_example
from paraphraser import paraphrase, OllamaParaphraser
import json

def test_pipeline():
    print("Testing generation pipeline...")
    
    # 1. Test Generator
    print("1. Testing generator...")
    ex = generate_example()
    print("Generated example keys:", ex.keys())
    assert "context" in ex
    assert "actions" in ex
    print("Generator OK.")

    # 2. Test Paraphraser (Mock connection check)
    print("2. Testing paraphraser with Ollama...")
    llm = OllamaParaphraser()
    
    # We'll just try one parahrase. 
    # If Ollama is not running, this will catch the exception or return None/original
    # But current implementation prints error and returns original.
    
    # Check if we can reach Ollama first to fail fast?
    import requests
    try:
        requests.get("http://localhost:11434")
        print("Ollama seems reachable.")
    except requests.ConnectionError:
        print("WARNING: Ollama is NOT reachable at localhost:11434. Paraphrasing will fail/fallback.")
        # We continue to show it handles fallback
    
    paraphrased = paraphrase(ex, llm)
    print("Paraphrased context:", paraphrased["context"])
    print(paraphrased)
    print("Pipeline test finished.")

if __name__ == "__main__":
    test_pipeline()
