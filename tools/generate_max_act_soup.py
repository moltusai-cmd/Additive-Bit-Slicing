import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import random
import os

model_id = "models/qwen3.5-0.8b"
save_path = "calibration_data.pt"
num_samples = 1024
seq_len = 512

def main():
    print(f"🥣 Préparation de la MAX-ACTIVATION SOUP pour {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # 1. Chargement des sources (Texte + Code)
    print("📦 Chargement des datasets (WikiText + CodeParrot)...")
    try:
        ds_text = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        ds_code = load_dataset('codeparrot/codeparrot-clean-valid', split='train')
    except Exception as e:
        print(f"⚠️ Erreur datasets: {e}. On utilise des sources alternatives...")
        ds_text = load_dataset('pauletaylor/wikipedia-simple', split='train')
        ds_code = load_dataset('codeparrot/codeparrot-clean-valid', split='train', streaming=True)

    all_tokens = []
    target_count = num_samples * seq_len
    
    print(f"🛠️ Génération du chaos fragmenté ({target_count} tokens)...")
    pbar = tqdm(total=target_count)
    
    # On itère pour remplir la soupe
    text_idx = 0
    code_iter = iter(ds_code)
    
    while len(all_tokens) < target_count:
        # Alternance Texte / Code
        if random.random() > 0.5:
            text = ds_text[text_idx % len(ds_text)]['text']
            text_idx += 1
        else:
            try:
                text = next(code_iter)['content']
            except:
                code_iter = iter(ds_code)
                text = next(code_iter)['content']
                
        toks = tokenizer.encode(text, add_special_tokens=False)
        
        if len(toks) > 16:
            # Fragment aléatoire entre 16 et 128 tokens
            f_size = random.randint(16, 128)
            if len(toks) > f_size:
                start = random.randint(0, len(toks) - f_size)
                fragment = toks[start : start + f_size]
                all_tokens.extend(fragment)
                pbar.update(len(fragment))

    # 3. Reshape et Shuffle
    print("\n🌪️ Mélange final et sauvegarde...")
    all_tokens = all_tokens[:target_count]
    final_data = torch.tensor(all_tokens).view(num_samples, seq_len)
    
    # Mélange des lignes pour éviter les patterns locaux
    final_data = final_data[torch.randperm(final_data.size(0))]
    
    torch.save(final_data, save_path)
    print(f"✅ SOUPE PRÊTE : {save_path} ({final_data.shape})")

if __name__ == "__main__":
    main()
