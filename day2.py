
positive_words = ["good", "great", "love", "happy", "excellent", "best"]
negative_words = ["bad", "hate", "awful", "terrible", "worst", "sad"]


text = "the food was good but the service was bad"
words = text.split()
pos_count = 0
neg_count = 0
for word in words:
    if word in positive_words:
        pos_count = pos_count + 1
    if word in negative_words:
        neg_count = neg_count + 1
        
def analyze(text):
 text = text.lower()
 words = text.split()
 pos = sum(1 for w in words if w in positive_words)
 neg = sum(1 for w in words if w in negative_words)
 if pos > neg:
  return "positive"
 elif neg > pos:
  return "negative"
 return "neutral"
print(analyze("I LOVE this, it is great"))
