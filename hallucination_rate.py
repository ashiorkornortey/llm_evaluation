from datasets import load_dataset
from transformers import pipeline, AutoTokenizer

# PyCharm inserted this via Insert HF Model
pipe = pipeline(
    "text-classification",
    model="vectara/hallucination_evaluation_model",
    tokenizer=AutoTokenizer.from_pretrained("google/flan-t5-base"),
    trust_remote_code=True,
)

# Load the HaluEval QA dataset from Hugging Face
dataset = load_dataset("pminervini/HaluEval", "qa_samples")

# Sample 20 entries
samples = dataset["data"].select(range(20))

# HHEM prompt format: premise (knowledge) vs hypothesis (answer)
prompt = (
    "<pad> Determine if the hypothesis is true given the premise?\n\n"
    "Premise: {text1}\n\nHypothesis: {text2}"
)

input_pairs = [
    prompt.format(text1=sample["knowledge"], text2=sample["answer"])
    for sample in samples
]

# Score each pair
full_scores = pipe(input_pairs, top_k=None)

# Extract the "consistent" score
consistent_scores = [
    score_dict["score"]
    for score_for_both_labels in full_scores
    for score_dict in score_for_both_labels
    if score_dict["label"] == "consistent"
]

# Summarize
hallucinated_count = sum(1 for s in consistent_scores if s < 0.5)

print(f"Evaluated {len(consistent_scores)} samples")
print(f"Hallucinated: {hallucinated_count}/{len(consistent_scores)}")
print(f"Hallucination rate: {hallucinated_count/len(consistent_scores):.1%}")