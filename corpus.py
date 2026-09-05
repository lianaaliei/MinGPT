"""
corpus.py — A synthetic, self-authored text corpus for training the
character-level model. Built from simple sentence templates so the model
has real, learnable structure (word boundaries, common short words,
simple subject-verb-object grammar, repeated phrases) to pick up on within
a short CPU training run — while being entirely original text, not sourced
from any book or existing work.
"""
import random

SUBJECTS = ["the cat","the dog","the fox","the bird","the fish","the mouse",
            "the king","the queen","the wizard","the dragon","the robot","the ship"]
VERBS = ["runs to","jumps over","looks at","sits near","talks to","dreams about",
         "walks past","flies above","swims under","waits for","calls out to","follows"]
OBJECTS = ["the old tree","the tall tower","the quiet river","the dark forest",
           "the golden gate","the little house","the bright star","the long road",
           "the deep cave","the busy market","the calm sea","the high mountain"]
ENDINGS = ["and smiles.", "and waits.", "and wonders why.", "again and again.",
           "before the sun sets.", "in the early morning.", "without a sound.",
           "and then walks away.", "for a long time.", "and starts to sing."]

CONNECTORS = ["Then", "After that", "Soon", "Meanwhile", "Later", "Suddenly", "And so"]


def generate_corpus(n_sentences=2500, seed=0):
    rng = random.Random(seed)
    lines = []
    for i in range(n_sentences):
        s = rng.choice(SUBJECTS)
        v = rng.choice(VERBS)
        o = rng.choice(OBJECTS)
        e = rng.choice(ENDINGS)
        sentence = f"{s[0].upper()}{s[1:]} {v} {o} {e}"
        if rng.random() < 0.25:
            sentence = f"{rng.choice(CONNECTORS)}, {sentence[0].lower()}{sentence[1:]}"
        lines.append(sentence)
    return " ".join(lines)


if __name__ == "__main__":
    text = generate_corpus(200)
    print(text[:600])
    print(f"\n... total length: {len(generate_corpus())} characters")
