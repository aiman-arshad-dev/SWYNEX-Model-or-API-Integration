from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "sshleifer/distilbart-cnn-12-6"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = """Artificial Intelligence is becoming increasingly useful in agriculture.
Farmers can use AI to analyse weather conditions, soil information,
irrigation, fertilizer usage and historical crop data.
Machine learning models can identify patterns in this information
and help predict crop yields. This can support farmers in making
better decisions and improving agricultural productivity."""

inputs = tokenizer(
    text,
    return_tensors="pt",
    max_length=1024,
    truncation=True
)

summary_ids = model.generate(
    inputs["input_ids"],
    max_length=50,
    min_length=20,
    num_beams=4,
    early_stopping=True
)

summary = tokenizer.decode(
    summary_ids[0],
    skip_special_tokens=True
)

print("INPUT TEXT:")
print(text)

print("\nGENERATED SUMMARY:")
print(summary)
