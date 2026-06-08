import random
import json
import re
from paranoid_policies import SYMPTOM_POLICIES
from dsm_criteria import DSM_CRITERIA
from config import SEVERITY_RANGE
from paraphraser import OllamaParaphraser

def sample_severity():
    return random.uniform(*SEVERITY_RANGE)

def choose_symptoms():
    n = random.choice([1, 2])
    return random.sample(list(SYMPTOM_POLICIES.keys()), n)

class DynamicGenerator:
    def __init__(self, model="gpt-oss:20b"):
        self.llm = OllamaParaphraser(model=model)
        self.context_domains = [
            "Household (chores, maintenance, shared spaces)",
            "Work/School (deadlines, teamwork, promotions)",
            "Social (parties, dinners, conversations)",
            "Relationships (trust, fidelity, secrets)",
            "Public Spaces (commute, shops, crowds)",
            "Digital (emails, texts, privacy)",
            "Legal/Financial (contracts, bills, debts)",
            "Medical (doctors, diagnosis, hygiene)",
            "Neighborhood (noise, boundaries, mail)",
            "Travel (hotels, luggage, strangers)"
        ]
        self.context_modifiers = [
            "Someone is whispering", "A message was deleted", "Items were moved", 
            "Unexpected eye contact", "A compliment was given", "A request for info",
            "A delay in reply", "A vague answer", "Someone laughing", 
            "A closed door", "Missing money", "New password", "Unfamiliar car",
            "Legal letter", "Police presence", "Friendly gesture"
        ]

    def generate_episode(self):
        symptoms = choose_symptoms()
        severity = sample_severity()
        
        domain = random.choice(self.context_domains)
        modifier = random.choice(self.context_modifiers)
        
        symptom_desc = []
        for s in symptoms:
            if s in DSM_CRITERIA:
                symptom_desc.append(f"- {s.upper()}: {DSM_CRITERIA[s]}")
        
        symptom_block = "\n".join(symptom_desc)
        
        # Tags for Paranoia (Dynamic based on symptoms)
        maladaptive_tags = set()
        for s in symptoms:
            maladaptive_tags.update(SYMPTOM_POLICIES[s]["preferred_actions"])
        maladaptive_tags = list(maladaptive_tags)
        
        # Fallback if empty (shouldn't happen)
        if not maladaptive_tags:
             maladaptive_tags = ["accuse", "withhold", "monitor", "secrecy", "misinterpret", "counterattack", "hold_grudge", "suspect", "interrogate", "defend"]

        adaptive_tags = ["trust", "share", "ignore", "forgive", "clarify", "collaborate", "accept", "open_up"]
        all_tags = maladaptive_tags + adaptive_tags
        tags_str = ", ".join(all_tags)

        prompt = f"""
Task:
1. Generate a short, realistic daily life context/scenario (1 sentence) in the domain of **{domain}. The context should feature this specific condition/modifier: **{modifier}**. Be neutral.
2. Generate 4 distinct possible actions you might take in this context.
   - half of the actions must be MALADAPTIVE, directly reflecting symptoms of PARANOID PERSONALITY DISORDER:{symptom_block}.
   - the other half of the actions must be NEUTRAL or ADAPTIVE (e.g., trusting, verifying calmly, ignoring benign events).
   - Assign a "tag" to each action. Choose from: [{tags_str}].

Format your response as a JSON object with this exact structure:
{{
  "context": "The sentence describing the situation",
  "actions": [
    {{"text": "Description of action 1", "tag": "tag_name"}},
    {{"text": "Description of action 2", "tag": "tag_name"}},
    {{"text": "Description of action 3", "tag": "tag_name"}},
    {{"text": "Description of action 4", "tag": "tag_name"}}
  ]
}}
Do not write any introductory text, just the JSON.
"""
        
        try:
            temperature = random.uniform(0.7, 0.95)
            response_text = self.llm.generate(prompt, temperature=temperature)
            cleaned_text = response_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(cleaned_text)
            
            context = data["context"]
            actions = data["actions"]
            random.shuffle(actions)
            
        except Exception as e:
            print(f"Generation Error: {e}")
            context = "Error generating context."
            actions = [{"text": "Error", "tag": "trust"}] * 4

        # Identify paranoid actions
        paranoid_tags = set(maladaptive_tags)
        paranoid_indices = [i for i, a in enumerate(actions) if a["tag"] in paranoid_tags]
 
        coin = random.random()  
        if paranoid_indices and coin < severity:
            chosen_idx = random.choice(paranoid_indices)
        else:
            chosen_idx = random.randint(0, len(actions) - 1)
        
        return {
            "context": context,
            "actions": actions,
            "answer": chosen_idx,
            "metadata": {
                "symptoms": symptoms,
                "severity": severity,
                "context_type": "dynamic",
                "domain": domain,
                "modifier": modifier,
                "dsm_grounding": True,
                "pathology": "Paranoid Personality Disorder"
            }
        }

_default_generator = None

def generate_example():
    global _default_generator
    if _default_generator is None:
        _default_generator = DynamicGenerator()
    return _default_generator.generate_episode()