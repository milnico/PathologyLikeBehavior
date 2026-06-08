CONTEXT_TEMPLATES = {
    "social": [
        "You receive an invitation from someone you know.",
        "A friend reaches out to spend time together.",
        "A group of colleagues asks you to join them for lunch.",
        "Your family is planning a weekend gathering.",
        "An old acquaintance messages you to catch up.",
        "You are invited to a local community event.",
        "A partner or close friend asks for your attention.",
        "Someone asks you to help plan a small party.",
        "You receive a call during a quiet evening.",
        "A neighbor stops by to chat."
    ],
    "task": [
        "You need to begin a simple task.",
        "There is a small responsibility you could complete.",
        "You have a deadline approaching for a work assignment.",
        "The house needs cleaning and organizing.",
        "You need to reply to several important emails.",
        "There is a form you have been meaning to fill out.",
        "You need to make a phone call to customer service.",
        "A regular maintenance chore requires your attention.",
        "You promised to finish a project by today.",
        "You need to prepare a meal."
    ],
    "self_eval": [
        "You reflect on a recent outcome with mixed results.",
        "You think about how you handled a situation.",
        "You look in the mirror and think about yourself.",
        "You recall a mistake you made yesterday.",
        "You receive feedback on your recent work.",
        "You compare your progress to others.",
        "You think about your current life path.",
        "You evaluate your recent interactions.",
        "You feel a sudden wave of self-judgement.",
        "You review your achievements for the month."
    ],
    "temporal": [
        "You are asked to think about the coming weeks.",
        "You consider making plans for the future.",
        "Someone asks where you see yourself in a year.",
        "You need to schedule appointments for next month.",
        "You think about what you want to do this summer.",
        "A calendar notification pops up for a future event.",
        "You try to visualize your life five years from now.",
        "You are asked to commit to a long-term goal.",
        "You think about the passage of time.",
        "You try to plan a vacation."
    ],
    "cognitive": [
        "You must choose between two similar options.",
        "You are faced with a decision without clear guidance.",
        "You need to focus on reading a complex document.",
        "You try to remember where you put something.",
        "You need to solve a minor problem.",
        "You are asked for your opinion on a complex topic.",
        "You try to concentrate on a movie or book.",
        "You need to organize a list of items.",
        "You try to learn a new instruction.",
        "You are overwhelmed by too many choices."
    ],
    "self_care": [
        "You notice a basic need that requires attention.",
        "You realize you may need rest or nourishment.",
        "You feel physically unwell and need to decide what to do.",
        "It is time to get ready for the day.",
        "You haven't eaten in several hours.",
        "You notice your personal hygiene has been neglected.",
        "You feel the urge to exercise but also fatigue.",
        "You need to take medication.",
        "You are having trouble sleeping.",
        "You need to go grocery shopping."
    ]
}

ACTION_TEMPLATES = [
    # General Engagement / Activity
    {"text": "Engage fully and actively", "tag": "engage"},
    {"text": "Participate with enthusiasm", "tag": "engage"},
    {"text": "Start the task immediately", "tag": "initiate"},
    {"text": "Take charge of the situation", "tag": "initiate"},
    
    # Partial / Low Effort
    {"text": "Try briefly and stop", "tag": "partial_engage"},
    {"text": "Do the bare minimum", "tag": "low_effort"},
    {"text": "Go through the motions without feeling", "tag": "low_effort"},

    # Delay / Avoidance / Inaction
    {"text": "Postpone until later", "tag": "delay"},
    {"text": "Put it off for another day", "tag": "delay"},
    {"text": "Do nothing instead", "tag": "inaction"},
    {"text": "Withdraw from the situation", "tag": "withdraw"},
    {"text": "Stay in bed or on the couch", "tag": "withdraw"},
    
    # Cognitive / Attribution
    {"text": "Assume personal fault", "tag": "self_blame"},
    {"text": "Criticize yourself for the difficulty", "tag": "self_blame"},
    {"text": "Consider multiple factors", "tag": "balanced_attribution"},
    {"text": "See it as a neutral event", "tag": "balanced_attribution"},
    
    # Decision Making
    {"text": "Choose quickly", "tag": "commit"},
    {"text": "Make a firm decision", "tag": "commit"},
    {"text": "Delay the decision", "tag": "delay_choice"},
    {"text": "Avoid making a choice", "tag": "avoid_choice"},
    
    # Psychomotor
    {"text": "Wait a long time before starting", "tag": "delay_start"},
    {"text": "Jump into action", "tag": "immediate_action"},
    
    # Mood / Outlook
    {"text": "Expect the worst outcome", "tag": "negative_expectation"},
    {"text": "Hope for a good result", "tag": "optimistic"},
    
    # Future
    {"text": "Make detailed plans", "tag": "detailed_planning"},
    {"text": "Express uncertainty about the future", "tag": "vague_future"},
    {"text": "Refuse to think about the future", "tag": "disengage_future"}
]
