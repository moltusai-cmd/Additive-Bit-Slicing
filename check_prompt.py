from transformers import AutoTokenizer
model_id = "models/qwen3.5-0.8b"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
text = "Once upon a time"
tokens = tokenizer.encode(text, add_special_tokens=False)
print(f"Tokens for '{text}': {tokens}")
for t in tokens:
    print(f"Token {t}: '{tokenizer.convert_ids_to_tokens(t)}'")
