"""
knowledge_base.py

This file stores the "ground truth" facts.
The system converts these facts into vectors (numbers) using a sentence embedding model.
Later, when checking a response, it finds the most similar fact using FAISS.

Key concept: Sentence embeddings turn text into a list of ~384 numbers.
Similar sentences have similar numbers, so we can compare them mathematically.
"""

# These are the facts our system knows. Think of it as a mini Wikipedia.
KNOWLEDGE_BASE = [
    # Space facts
    "Neil Armstrong was the first person to walk on the Moon on July 20, 1969.",
    "The Apollo 11 mission landed on the Moon in 1969.",
    "Buzz Aldrin was the second person to walk on the Moon.",
    "The Moon is approximately 384,400 kilometers from Earth.",
    "NASA stands for National Aeronautics and Space Administration.",

    # Science facts
    "Water boils at 100 degrees Celsius at sea level.",
    "Water freezes at 0 degrees Celsius.",
    "The speed of light is approximately 299,792 kilometers per second.",
    "DNA stands for deoxyribonucleic acid.",
    "The human body has 206 bones.",

    # History facts
    "World War II ended in 1945.",
    "World War I started in 1914.",
    "The Berlin Wall fell in 1989.",
    "India gained independence from Britain on August 15, 1947.",
    "Mahatma Gandhi was a leader of the Indian independence movement.",

    # Geography facts
    "Mount Everest is the highest mountain in the world at 8,849 meters.",
    "The Amazon River is the largest river by water flow in the world.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "Australia is both a continent and a country.",
    "The capital of France is Paris.",

    # Technology facts
    "Python is a high-level programming language created by Guido van Rossum.",
    "The internet was invented in the late 1960s as ARPANET.",
    "A CPU is the Central Processing Unit, the brain of a computer.",
    "RAM stands for Random Access Memory.",
    "HTML stands for HyperText Markup Language.",
]
