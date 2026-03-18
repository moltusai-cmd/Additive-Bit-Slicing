import sys
import subprocess
from transformers import AutoTokenizer

MODEL_PATH = "qwen3.5-0.8b-w1a8-ninja-full.nb"
TOKENIZER_PATH = "models/qwen3.5-0.8b"

def main():
    if len(sys.argv) < 2:
        print("Usage: python chat.py \"Your prompt here\"")
        sys.exit(1)

    prompt = sys.argv[1]
    print(f"🤖 User: {prompt}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    # Encode prompt, ignoring BOS token as Qwen doesn't use standard BOS
    tokens = tokenizer.encode(prompt)
    
    # Convert tokens to string arguments for the C program
    token_args = [str(t) for t in tokens]
    
    cmd = ["./ninja_engine", MODEL_PATH] + token_args
    print(f"⚡ Running Ninja Engine...")
    
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    output_tokens = []
    output_text = "🥷 Ninja: "
    print(output_text, end="")
    
    # Read output as it comes
    for line in process.stdout:
        # Extract numbers from the output
        parts = line.strip().split()
        for p in parts:
            if p.isdigit():
                tok = int(p)
                output_tokens.append(tok)
                # Decode the entire sequence so far to handle multi-token characters correctly
                current_text = tokenizer.decode(output_tokens)
                # Print the new part
                sys.stdout.write("\r" + output_text + current_text)
                sys.stdout.flush()

    print("\n")
    process.wait()

if __name__ == "__main__":
    main()
