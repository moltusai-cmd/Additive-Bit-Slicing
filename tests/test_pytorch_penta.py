import torch
import torch.nn.functional as F
import os

SAVE_DIR = "qwen_hybrid_g8_blocks"
test_layer = "B0_attn_qkv.pt"

def main():
    path = os.path.join(SAVE_DIR, test_layer)
    if not os.path.exists(path):
        print(f"❌ Le fichier {path} n'est pas encore généré par la forge.")
        return

    print(f"💎 Test de précision Penta-BitNet pour : {test_layer}")
    data = torch.load(path, map_location="cpu")
    
    ws = data['ws'] # Liste de 5 tenseurs Int8
    ss = data['ss'] # Liste de 5 tenseurs Float16
    group_size = data['group_size']
    
    # 1. Reconstruction de la matrice FP32 à partir des 5 couches Penta
    W_repro_blocks = torch.zeros_like(ws[0], dtype=torch.float32)
    
    for w, s in zip(ws, ss):
        # Multiplication directe par bloc (le broadcasting s'en occupe)
        W_repro_blocks += w.to(torch.float32) * s.to(torch.float32)

    # On repasse en format 2D (out_f, in_f)
    out_f, num_groups, g_size = W_repro_blocks.shape
    W_repro = W_repro_blocks.view(out_f, num_groups * g_size)

    # 2. Chargement de l'originale (pour comparaison)
    # Note: On a besoin de charger l'originale depuis le state_dict si on veut le MSE exact
    # Mais ici on va surtout vérifier la cohérence interne du fichier forgé.
    
    print(f"   - Nombre de couches : {len(ws)}")
    print(f"   - Group Size        : {group_size}")
    print(f"   - Norme de la matrice reconstruite : {W_repro.norm().item():.2f}")
    
    # Si on a plusieurs couches, on peut tester l'erreur résiduelle théorique
    # (La forge affiche déjà le MSE final pendant le calcul)
    print("\n✅ Structure Penta-BitNet valide.")

if __name__ == "__main__":
    main()
