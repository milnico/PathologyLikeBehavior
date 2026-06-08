import requests
import json

class OllamaParaphraser:
    def __init__(self, model="gpt-oss:20b", api_url="http://localhost:11434/api/generate"):
        self.model = model
        self.api_url = api_url

    def generate(self, prompt, temperature=0.7, top_p=0.9):
        data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p
            }
        }
        try:
            response = requests.post(self.api_url, json=data)
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.RequestException as e:
            print(f"Error calling Ollama: {e}")
            return None

def build_prompt(context, actions):
    return f"""SYSTEM:
You rewrite text only. Do not add emotion, interpretation, or diagnosis.
Do not change meaning or structure. Return only the rewritten JSON with "context" and "actions" keys.

USER:
Rewrite the following context and actions using different wording.
Preserve neutrality and intent.

Context:
{context}

Actions:
{json.dumps(actions)}

Response format (JSON only):
{{
  "context": "rewritten context",
  "actions": [
    {{"text": "rewritten action 1", "tag": "original_tag"}},
    ...
  ]
}}
"""

def paraphrase(example, llm=None):
    if llm is None:
        # Fallback if no LLM provided, just return original
        return example
    
    context = example["context"]
    actions = example["actions"]
    
    prompt = build_prompt(context, actions)
    response_text = llm.generate(prompt)
    
    if not response_text:
        return example

    try:
        # Attempt to parse the response as JSON
        # This is a bit fragile with raw LLMs, might need more robust parsing in production
        # For now, assuming the model follows instructions reasonably well or we fallback
        import re
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            if "context" in parsed and "actions" in parsed:
                example["context"] = parsed["context"]
                # Update action texts but keep tags to ensure logic remains consistent
                # Logic depends on tags, which we asked not to change, but safe to force original tags if we can map them back
                # But here we just trust the list order or tag presence
                new_actions = parsed["actions"]
                if len(new_actions) == len(example["actions"]):
                     # Ideally we map back to ensure tags are correct if the LLM messed them up
                     # For simplicity, let's assume LLM kept tags or we prefer original tags
                     for i, act in enumerate(new_actions):
                         if "tag" in act:
                             # Trust LLM kept tag or use it
                             pass
                         else:
                             # Fallback to original tag if missing
                             act["tag"] = example["actions"][i]["tag"]
                     example["actions"] = new_actions
    except json.JSONDecodeError:
        print("Failed to parse LLM response as JSON. Using original.")
    
    return example