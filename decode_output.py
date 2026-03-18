import sys
from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("models/qwen3.5-0.8b")

# Read tokens from standard input
input_text = sys.stdin.read()

# Extract numbers (tokens)
tokens = [int(x) for x in input_text.split() if x.isdigit()]

if not tokens:
    print("No tokens found.")
    sys.exit(1)

print("Decoded text:")
print(tokenizer.decode(tokens))
