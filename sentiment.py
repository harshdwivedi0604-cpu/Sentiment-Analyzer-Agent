import string
import random

# Full Dataset
all_data = [
    ("I absolutely love this movie, it was fantastic!", "positive"),
    ("Great acting, brilliant storyline, highly recommended.", "positive"),
    ("Wonderful experience, enjoyed every minute of it.", "positive"),
    ("Awesome film with superb performances.", "positive"),
    ("Best movie I have seen all year, truly amazing.", "positive"),
    ("Delighted with the outcome, pure joy.", "positive"),
    ("The plot was inspiring and beautiful.", "positive"),
    ("Outstanding direction and brilliant visuals.", "positive"),
    ("Loved every single character, great work.", "positive"),
    ("An excellent and cheerful story from start to finish.", "positive"),
    ("Terrible movie, waste of time and money.", "negative"),
    ("Horrible acting and a completely boring plot.", "negative"),
    ("I hated this film, it was absolute garbage.", "negative"),
    ("Awful experience, extremely disappointed.", "negative"),
    ("Worst direction ever, miserable story.", "negative"),
    ("Gave me a headache, very dull and depressing.", "negative"),
    ("Bad script and pathetic performances.", "negative"),
    ("Poor pacing and utterly useless dialogue.", "negative"),
    ("Upsettingly bad, do not watch this.", "negative"),
    ("A tragic waste of talent, thoroughly annoying.", "negative")
]

# Shuffle data so positive and negative examples are mixed before splitting
random.seed(42)
random.shuffle(all_data)

# 1. Train-Test Split (80% Train, 20% Test)
split = int(len(all_data) * 0.8)
train_set = all_data[:split]   # First 80% to learn from
test_set = all_data[split:]    # Last 20% kept hidden to test

print("training on", len(train_set), "| testing on", len(test_set))


# Helper functions and Model Trainer
def clean_text(text: str) -> list[str]:
    text_clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return text_clean.split()

def train_model(data):
    pos_counts = {}
    neg_counts = {}
    for text, label in data:
        words = clean_text(text)
        for word in words:
            if label == "positive":
                pos_counts[word] = pos_counts.get(word, 0) + 1
            elif label == "negative":
                neg_counts[word] = neg_counts.get(word, 0) + 1
    return pos_counts, neg_counts

pos_counts, neg_counts = train_model(train_set)

def classify(text: str) -> str:
    """Predicts sentiment label ('positive', 'negative', or 'neutral')."""
    words = clean_text(text)
    pos_score = sum(pos_counts.get(w, 0) for w in words)
    neg_score = sum(neg_counts.get(w, 0) for w in words)
    
    if pos_score > neg_score:
        return "positive"
    elif neg_score > pos_score:
        return "negative"
    else:
        return "neutral"


# 2. Measure Accuracy on Unseen Test Data
correct = 0
for text, true_label in test_set:
    pred = classify(text)   # Your learned classifier
    if pred == true_label:
        correct = correct + 1

accuracy = correct / len(test_set)
print("Accuracy:", round(accuracy * 100), "%")