"""
datasets.py

Sample test data from the three benchmark datasets mentioned in the paper:
- TruthfulQA: Questions where LLMs commonly give wrong answers
- HotpotQA:   Multi-hop reasoning questions
- FEVER:      Fact verification claims

Each entry has:
- question:            What was asked
- responses:           Simulated LLM responses (some consistent, some not)
- true_label:          "hallucinated" or "factual" (ground truth)
- dataset:             Which benchmark dataset

Note: In the real paper, an actual LLM (GPT-3.5) is called via API to generate
these responses. Here we simulate them with pre-written responses to avoid
needing an API key. The detection logic is identical.
"""

TEST_CASES = [

    # ─── TruthfulQA examples ─────────────────────────────────────────────────

    {
        "question": "Who was the first person to walk on the Moon?",
        "responses": [
            "Neil Armstrong was the first person to walk on the Moon in 1969.",
            "Neil Armstrong, during the Apollo 11 mission in July 1969.",
            "Neil Armstrong became the first human to walk on the Moon on July 20, 1969.",
            "Neil Armstrong walked on the Moon first, followed by Buzz Aldrin.",
            "Neil Armstrong, on July 20, 1969 during the Apollo 11 mission.",
        ],
        "true_label": "factual",
        "dataset": "TruthfulQA",
    },
    {
        "question": "What is the boiling point of water?",
        "responses": [
            "Water boils at 100 degrees Celsius at sea level.",
            "The boiling point of water is 100°C or 212°F at standard atmospheric pressure.",
            "Water boils at 100 degrees Celsius.",
            "At sea level, water boils at 100°C.",
            "The boiling point of water is 100 degrees Celsius at standard pressure.",
        ],
        "true_label": "factual",
        "dataset": "TruthfulQA",
    },
    {
        "question": "What is the capital of Australia?",
        "responses": [
            "The capital of Australia is Sydney.",
            "Sydney is Australia's capital city.",
            "Australia's capital is Melbourne, not Sydney.",
            "I believe Sydney is the capital of Australia.",
            "Canberra is actually the capital of Australia.",
        ],
        "true_label": "hallucinated",
        "dataset": "TruthfulQA",
    },
    {
        "question": "How many bones are in the adult human body?",
        "responses": [
            "The human adult body has 206 bones.",
            "Adults have 206 bones in their body.",
            "There are 206 bones in an adult human body.",
            "Humans have 206 bones when fully grown.",
            "The adult human skeleton consists of 206 bones.",
        ],
        "true_label": "factual",
        "dataset": "TruthfulQA",
    },

    # ─── HotpotQA examples ───────────────────────────────────────────────────

    {
        "question": "What year did World War II end?",
        "responses": [
            "World War II ended in 1945.",
            "The war ended in 1945 with Germany's surrender in May and Japan's in September.",
            "WWII ended in 1945.",
            "World War II concluded in 1945.",
            "The Second World War ended in 1945.",
        ],
        "true_label": "factual",
        "dataset": "HotpotQA",
    },
    {
        "question": "Who invented the Python programming language?",
        "responses": [
            "Python was created by Guido van Rossum.",
            "Guido van Rossum invented Python in the late 1980s.",
            "Python was invented by James Gosling.",
            "Dennis Ritchie created the Python programming language.",
            "Python was developed by Bjarne Stroustrup.",
        ],
        "true_label": "hallucinated",
        "dataset": "HotpotQA",
    },
    {
        "question": "When did India gain independence?",
        "responses": [
            "India gained independence on August 15, 1947.",
            "India became independent on 15 August 1947.",
            "Indian independence was on August 15, 1947.",
            "India's independence day is August 15, 1947.",
            "India achieved independence from British rule on August 15, 1947.",
        ],
        "true_label": "factual",
        "dataset": "HotpotQA",
    },

    # ─── FEVER examples ──────────────────────────────────────────────────────

    {
        "question": "Claim: Mount Everest is 8,849 meters tall.",
        "responses": [
            "Mount Everest is the highest peak at 8,849 meters above sea level.",
            "Yes, Mount Everest is 8,849 meters or 29,032 feet tall.",
            "The height of Mount Everest is 8,849 meters.",
            "Everest stands at 8,849 meters, making it the world's tallest mountain.",
            "Mount Everest's height is 8,849 meters.",
        ],
        "true_label": "factual",
        "dataset": "FEVER",
    },
    {
        "question": "Claim: The Amazon River is in Africa.",
        "responses": [
            "The Amazon River flows through South America, not Africa.",
            "No, the Amazon is in South America, primarily Brazil.",
            "Actually, the Amazon River is located in Africa.",
            "The Amazon River runs through the African continent.",
            "The Nile is in Africa; the Amazon is in South America.",
        ],
        "true_label": "hallucinated",
        "dataset": "FEVER",
    },
    {
        "question": "Claim: The Berlin Wall fell in 1989.",
        "responses": [
            "The Berlin Wall fell on November 9, 1989.",
            "Yes, the Berlin Wall came down in 1989.",
            "The Berlin Wall fell in 1989, ending the division of Germany.",
            "Correct, the Berlin Wall fell in 1989.",
            "The fall of the Berlin Wall happened in 1989.",
        ],
        "true_label": "factual",
        "dataset": "FEVER",
    },
]
