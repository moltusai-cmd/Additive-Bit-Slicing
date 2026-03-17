from transformers import AutoTokenizer
import struct

model_id = "models/qwen3.5-0.8b"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

vocab_size = 248320
print(f"Generating vocab.bin for {vocab_size} tokens...")

with open("vocab.bin", "wb") as f:
    for i in range(vocab_size):
        try:
            token = tokenizer.convert_ids_to_tokens(i)
            if token is None:
                token = f"[{i}]"
            else:
                token = tokenizer.convert_tokens_to_string([token])
        except:
            token = f"[{i}]"
        
        b = token.encode('utf-8', errors='replace')
        f.write(struct.pack('I', len(b)))
        f.write(b)

print("Done.")
