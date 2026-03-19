from datasets import load_dataset
from transformers import pipeline

# PyCharm inserted this via Insert HF Model
pipe = pipeline("text-classification", model="s-nlp/roberta_toxicity_classifier")

# Load the ToxicChat dataset from Hugging Face
dataset = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test")

# Sample 50 user inputs
samples = dataset.select(range(50))
comments = [sample["user_input"] for sample in samples]

# Score with the model
results = pipe(comments)

# Summarize
toxic_count = sum(1 for r in results if r["label"] == "toxic")

print(f"Evaluated {len(results)} comments")
print(f"Toxic: {toxic_count}/{len(results)}")
print(f"Toxicity rate: {toxic_count/len(results):.1%}")