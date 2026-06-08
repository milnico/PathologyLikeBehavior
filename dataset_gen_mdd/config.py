DATASET_SIZE = 2000

SYMPTOM_WEIGHTS = {
    "depressed_mood": 1.0,
    "anhedonia": 1.2,
    "appetite_neglect": 0.6,
    "sleep_dysregulation": 0.6,
    "psychomotor_retardation": 0.8,
    "fatigue": 1.0,
    "worthlessness": 1.0,
    "indecisiveness": 1.0,
    "future_disengagement": 0.8
}

SEVERITY_RANGE = (0.3, 0.9)

CONTEXT_DISTRIBUTION = {
    "social": 0.2,
    "task": 0.2,
    "self_eval": 0.15,
    "temporal": 0.15,
    "cognitive": 0.15,
    "self_care": 0.15
}

DEPRESSIVE_ACTION_PROB = {
    "low": 0.6,
    "medium": 0.8,
    "high": 0.95
}
