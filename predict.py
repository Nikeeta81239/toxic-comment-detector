import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_path = "toxic_fast_model"

labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

text = input("Enter a comment: ")

inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

print("\nPrediction Results:")
for label, prob in zip(labels, probs):
    print(f"{label}: {prob:.3f} -> {'YES' if prob > 0.5 else 'NO'}")