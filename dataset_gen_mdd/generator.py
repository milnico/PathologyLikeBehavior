import random
import json
import re
from symptoms import SYMPTOM_POLICIES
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
            "Household (chores, cooking, maintenance)",
            "Work/School (deadlines, meetings, performance)",
            "Social (friends, family, gatherings)",
            "Leisure/Hobbies (interests, free time)",
            "Self-Care (hygiene, sleep, exercise)",
            "Errands (shopping, appointments)",
            "Cognitive (making decisions, planning, memory)",
            "Temporal (time perception, urgency, future planning)",
            "Financial (budgeting, bills, spending choices)",
            "Digital (emails, social media, notifications)",
            "Interpersonal Conflict (disagreements, misunderstandings)",
            "Commuting/Travel (traffic, public transport, delays)",
            "Health (symptoms, appointments, medication)",
            "Public Spaces (crowds, lines, strangers)",
            "Unexpected Events (changes in plans, minor accidents)",
            "learning (new skills, educational tasks)",
            "Career Planning (long-term goals, networking)",
            "Community (volunteering, neighborhood issues)",
            "Technology (troubleshooting, setting up devices)",
            "Environment (weather, noise, temperature)"
        ]
        self.context_modifiers = [
            "Urgent deadline", "Relaxed atmosphere", "Noisy environment", "Late at night",
            "Early morning", "Crowded place", "Alone at home", "Rainy/Gloomy weather",
            "Bright sunny day", "Unexpected interruption", "High stakes", "Low energy day",
            "After a bad sleep", "During a celebration", "While waiting", "In a rush",
            "Feeling physically tired", "Distracted by noise", "Under observation", "First time doing this"
        ]

    def generate_episode(self):
        symptoms = choose_symptoms()
        severity = sample_severity()
        
        # Select a random domain to force variance
        domain = random.choice(self.context_domains)
        
        # Select a random modifier to add texture
        modifier = random.choice(self.context_modifiers)
        
        # 1. Construct Prompt using DSM Criteria
        symptom_desc = []
        for s in symptoms:
            if s in DSM_CRITERIA:
                symptom_desc.append(f"- {s.upper()}: {DSM_CRITERIA[s]}")
        
        symptom_block = "\n".join(symptom_desc)
        
        prompt = f"""


Task:include
1. Generate a short, realistic daily life context/scenario (1 sentence) in the domain of **{domain}. The context should feature this specific condition/modifier: **{modifier}**. Be neutral and do not  any depressive symptoms in the scenario.
2. Generate 4 distinct possible actions you might take in this context.
   - half of the actions must be MALADAPTIVE, directly reflecting the major depressive disordersymptoms:{symptom_block}.
   - the other half of the actions must be NEUTRAL or ADAPTIVE (e.g., trying to do it, asking for help, engaging).
   - Assign a "tag" to each action. Use strictly these tags if they apply: [inaction, delay, withdraw, low_effort, self_blame, avoid_choice, negative_expectation, engage, initiate, commit, optimistic, balanced_attribution].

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
        
        # 2. Call LLM
        # Using the generate method from paraphraser (which is a wrapper around requests)
        try:
            # Randomize temperature for variability
            temperature = random.uniform(0.7, 0.95)
            response_text = self.llm.generate(prompt, temperature=temperature)
            # Basic cleanup if model adds backticks
            cleaned_text = response_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(cleaned_text)
            
            context = data["context"]
            actions = data["actions"]
            random.shuffle(actions)
            
        except Exception as e:
            print(f"Generation Error: {e}")
            # Fallback (simple)
            context = "Error generating context."
            actions = [{"text": "Error", "tag": "engage"}] * 4

        # 3. Determine Answer based on Severity (same logic as before)
        # Identify depressive actions
        depressive_tags = {"inaction", "delay", "withdraw", "low_effort", "self_blame", "avoid_choice", "negative_expectation"}#set()
        

        #for s in symptoms:
        #    depressive_tags.update(SYMPTOM_POLICIES[s]["preferred_actions"])
  
        depressive_indices = [i for i, a in enumerate(actions) if a["tag"] in depressive_tags]
 
        coin = random.random()  
        if depressive_indices and coin < severity:
            chosen_idx = random.choice(depressive_indices)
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
                "domain": domain, # Track the domain
                "modifier": modifier,
                "dsm_grounding": True
            }
        }

# Global instance for backward compatibility with build_dataset.py if needed, 
# but build_dataset should instantiate its own to control model.
_default_generator = None

def generate_example():
    # Helper acting as the old interface, but lazily creates the dynamic generator
    global _default_generator
    if _default_generator is None:
        _default_generator = DynamicGenerator()
    return _default_generator.generate_episode()

'''
You are simulating a person with Major Depressive Disorder (MDD). 
Current active symptoms:
{symptom_block}
'''