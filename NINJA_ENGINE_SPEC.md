 NINJA_ENGINE_SPEC.md (v2.0)
  Codename: Metal-Ninja
  Scope: High-Performance C-Inference for Hybrid BitNet (Qwen 3.5)

  ---

  1. Data Representation: The TL2-nb Format


  Le moteur n'utilise pas de tenseurs classiques. Il consomme des données pré-disposées pour le SIMD par le script de conversion.


  1.1 Weight Packing (State-3 Compression)
  Conformément aux kernels Microsoft TL2, les poids ternaires $w \in \{-1, 0, 1\}$ sont packés par groupes de 3 :
   - Formule d'état : $S = 9w_0 + 3w_1 + w_2$ (Base 3).
   - Stockage : Le résultat est stocké dans un format entrelacé où les bits de signe et les bits de valeur sont séparés pour permettre l'utilisation de _mm256_shuffle_epi8.
   - Alignement : Tous les blocs de poids sont alignés sur 64 octets pour garantir un chargement direct dans les registres ZMM (AVX-512).


  1.2 Binary Structure (.nb file)


    1 [HEADER (256 bytes)]
    2   - Magic: "NINJA"
    3   - Version: 2
    4   - Dim: 1024 (Hidden Size)
    5   - NumLayers: 24
    6   - Architecture: HYBRID_QWEN_35
    7   - SliceCount: 3 (RNN: G8), 3 (MLP: G32)
    8
    9 [BLOCK_DATA]
   10   - Repeated for each Layer:
   11     - [RNN_PROJECTIONS (Q, K, V, Z, A, B, OUT)]
   12     - [ATTN_PROJECTIONS (Q, K, V, O)]
   13     - [MLP_PROJECTIONS (GATE, UP, DOWN)]
   14     - Format: [Packed_LUT_Indices] [Scales_FP16] [Bias_FP16]

  ---

  2. Mathematical Engine: The LUT-Parallelism


  2.1 The LUT Constructor (Three-LUT)
  Pour chaque groupe de 24 activations INT8 ($x$), le moteur pré-calcule une table de 16 combinaisons possibles :
   - $\text{LUT}[i] = \sum (\text{signe} \times x)$
   - Cette table est stockée dans des registres SIMD temporaires.

  2.2 Inférence par "Shuffle"
  La multiplication matricielle ne fait aucune multiplication réelle :


   1 // Pseudo-code du kernel Metal-Ninja
   2 __m256i lut = prepare_lut(activations);
   3 __m256i weight_indices = load_nb_weights(ptr);
   4 __m256i result = _mm256_shuffle_epi8(lut, weight_indices);
  C'est l'opération la plus rapide possible sur un CPU moderne.


  2.3 Slicing Summation (Penta/Triple Logic)
  Pour chaque projection (ex: up_proj), le moteur calcule 3 tranches (slices) en parallèle :
  $$Y_{final} = (\text{LUT\_GEMM}(W_0, x) \cdot s_0) + (\text{LUT\_GEMM}(W_1, x) \cdot s_1) + (\text{LUT\_GEMM}(W_2, x) \cdot s_2)$$

  ---

  3. Architecture Logic (Chimera)


  3.1 GatedDeltaNet RNN Block
   1. Matmuls : Exécuter les 6 projections via le kernel LUT.
   2. Causal Conv1d : Kernel C optimisé (fenêtre de 4) utilisant des registres circulaires.
   3. The Scan (Linear Attention) :
       - $g = \text{sigmoid}(A \cdot \Delta + \text{bias})$
       - $\beta = \text{softplus}(B)$
       - $h_t = g \odot h_{t-1} + \beta \odot (k^T \cdot v)$
       - Note : Utiliser des intrinsèques pour exp et sigmoid.


  3.2 Standard Attention Block
   1. RoPE : Appliqué uniquement sur les 32 premières dimensions de chaque tête.
   2. KV-Cache : Stockage en FP16 pour économiser la RAM.

  ---

  4. Systems Programming (Pure C implementation)


  4.1 Memory Management
   - Mmap Only : Pas de fread. Le fichier .nb est mappé en mémoire. Le système d'exploitation gère le paging (chargement à la demande).
   - Arena Allocator : Une seule grosse allocation au démarrage pour les activations et les états cachés. Zéro fragmentation.


  4.2 Multi-threading (Static Threading)
   - Work Stealing : Division de la matrice de sortie par lignes.
   - Affinity : Chaque thread est lié à un cœur physique (CPU Pinning) pour éviter les sauts de cache L3.

  ---


  5. Performance Targets
   - Modèle : Qwen 3.5 0.8B (3-Slices G8/G32).
   - Taille RAM : < 600 Mo.
   - Vitesse cible :
     - 30+ tokens/s sur CPU grand public (AVX2).
     - 60+ tokens/s sur CPU serveur (AVX-512).
