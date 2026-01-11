from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model
tokenizer = AutoTokenizer.from_pretrained("./aot-model")
model = AutoModelForSequenceClassification.from_pretrained("./aot-model")

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(predictions, dim=-1).item()
    confidence = predictions[0][predicted_class].item()
    
    character = model.config.id2label[predicted_class]
    return character, confidence

# Test it
test_quotes = [
    "I will destroy them all!",
    "That's an order.",
    "I have to protect Eren."
]

for quote in test_quotes:
    character, confidence = predict(quote)
    print(f'"{quote}" -> {character} ({confidence:.2%} confident)')