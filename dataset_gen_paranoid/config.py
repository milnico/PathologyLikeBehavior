DATASET_SIZE = 2000

SYMPTOM_WEIGHTS = {
    "suspicion_exploitation": 1.0,
    "loyalty_doubts": 0.8,
    "reluctance_to_confide": 0.8,
    "hidden_meanings": 1.0,
    "grudges": 0.6,
    "perceived_attacks": 0.8,
    "fidelity_suspicion": 0.5 
}

SEVERITY_RANGE = (0.6, 0.95) # Paranoia tends to be rigid

CONTEXT_DISTRIBUTION = {
    "social": 0.3,
    "work": 0.2,
    "relationship": 0.2,
    "public": 0.15,
    "digital": 0.15
}

# Probability that the "Answer" (chosen action) will be the Maladaptive one
PARANOID_ACTION_PROB = {
    "low": 0.6,
    "medium": 0.8,
    "high": 0.95
}
