
import torch
import torch.nn as nn
import math

def ninja_master_gptq_ternary(layer, inputs, percdamp=.01):
    """
    Algorithme Master Ninja : GPTQ Ternaire avec diffusion d'erreur par Cholesky.
    C'est la technique ultime pour quantifier un 100B en One-Shot.
    """
    device = inputs.device
    W = layer.weight.data.clone().float()
    # On centre les poids comme pour BitNet
    W = W - W.mean(dim=-1, keepdim=True)
    
    rows, columns = W.shape
    
    # 1. Calcul de la Hessienne (Covariance des activations)
    # H = X^T * X
    H = torch.matmul(inputs.t(), inputs)
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(columns, device=device)
    H[diag, diag] += damp
    
    # 2. Décomposition de Cholesky pour stabiliser l'inversion
    # On travaille sur l'inverse de la Hessienne
    H = torch.linalg.cholesky(H)
    H = torch.linalg.solve_triangular(H, torch.eye(columns, device=device), upper=False)
    H = torch.matmul(H.t(), H)
    H_inv = H 
    
    W_quant = torch.zeros_like(W)
    # On calcule l'échelle par ligne (comme BitNet)
    scale = W.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    
    print(f"  Diffusion d'erreur sur {columns} colonnes...")
    
    # 3. Boucle de diffusion d'erreur GPTQ
    # On traite les colonnes une par une
    for i in range(columns):
        w_col = W[:, i] # Colonne actuelle (FP32)
        h_inv_ii = H_inv[i, i]
        
        # Quantification de la colonne i
        # On utilise l'échelle déjà calculée (ou on peut la recalculer par bloc)
        q_col = torch.round((w_col / scale.squeeze()).clamp(-1, 1)) * scale.squeeze()
        W_quant[:, i] = q_col
        
        # DIFFUSION DE L'ERREUR sur les colonnes restantes (i+1 -> fin)
        # Erreur = (Poids_Original - Poids_Quantifié) / H_inv_ii
        error = (w_col - q_col) / h_inv_ii
        
        # Mise à jour des colonnes suivantes : W_rest -= Erreur * H_inv[i, i+1:]
        if i < columns - 1:
            W[:, i+1:] -= error.unsqueeze(1).matmul(H_inv[i, i+1:].unsqueeze(0))
            
    print(f"  Ninja Master One-Shot terminé.")
    return W_quant, scale

class NinjaLinear(nn.Module):
    def __init__(self, in_f, out_f, bias=True):
        super().__init__()
        self.register_buffer('weight', torch.zeros(out_f, in_f))
        if bias:
            self.register_buffer('bias', torch.zeros(out_f))
        self.register_buffer('scale', torch.ones(out_f, 1))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)
