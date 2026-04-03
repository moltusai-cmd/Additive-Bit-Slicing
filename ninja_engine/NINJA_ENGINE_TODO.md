 NINJA_ENGINE_TODO.md
  Project: Metal-Ninja (Pure C Inference Engine)
  Goal: BitNet 1.58-bit High-Speed Inference for Qwen 3.5

  ---


  🟦 PHASE 1 : Infrastructure & Loader (The Foundation)
  Objectif : Charger le modèle .nb en mémoire de manière "Zero-Copy" et valider l'intégrité des données.


   - [ ] 1.1 Structure de Données : Définir les struct C pour NinjaModel, NinjaLayer et NinjaSlice.
   - [ ] 1.2 Mmap Loader : Implémenter le chargement via mmap() et le parsing du header "NINJA".
   - [ ] 1.3 Layer Indexing : Créer une table de pointeurs pour accéder instantanément à n'importe quelle couche (B0..B23).


  ✅ Validation (Tests)
   - Unit Test : test_header_parser -> Vérifier que Dim=1024, Layers=24 et Version=2 sont lus correctement.
   - Unit Test : test_memory_alignment -> Vérifier que les pointeurs de poids sont alignés sur 64 octets (indispensable pour l'AVX).
   - Integration Test : Comparer la somme de contrôle (checksum) d'un poids extrait en C avec son original en Python.

  ---


  🟨 PHASE 2 : Math Kernels TL2 (The Brain)
  Objectif : Implémenter la multiplication BitNet via Look-Up Table (LUT) en utilisant les instructions SIMD.


   - [ ] 2.1 LUT Constructor : Coder le three_lut_ctor qui pré-calcule les 16 combinaisons d'activations.
   - [ ] 2.2 SIMD Dot Product : Implémenter la boucle _mm256_shuffle_epi8 pour l'inférence.
   - [ ] 2.3 Multi-Slice Accumulator : Gérer la sommation des 3 tranches (G8/G16/G32) et l'application des échelles FP16.


  ✅ Validation (Tests)
   - Unit Test : test_kernel_precision -> Comparer le résultat d'une MatMul (1x1024 @ 1024x1024) entre le C et le script Python test_wide_middle.
   - Unit Test : test_scaling_logic -> Vérifier que G8 et G32 appliquent les échelles aux bons offsets.
   - Integration Test : Injecter un vecteur de 1.0 et vérifier que la sortie C correspond à la somme des poids du modèle.

  ---


  🟩 PHASE 3 : Architecture Chimère (The Logic)
  Objectif : Assembler les blocs Attention et RNN selon les spécifications de Qwen 3.5.


   - [ ] 3.1 RMSNorm & Residuals : Implémenter la normalisation et l'addition résiduelle en SIMD.
   - [ ] 3.2 RNN Block (GatedDeltaNet) : Coder la Causal Conv1d (fenêtre de 4) et le "State Update" (Scan).
   - [ ] 3.3 Attention Block : Implémenter le Softmax et le RoPE partiel (32 dims).


  ✅ Validation (Tests)
   - Unit Test : test_rope_rotation -> Vérifier les angles de rotation sur un vecteur connu.
   - Unit Test : test_rnn_state_persistence -> Vérifier que l'état $h_t$ évolue correctement sur 2 tokens successifs.
   - Integration Test : Faire un "Forward" d'un bloc complet (B0) et comparer avec le résultat PyTorch (Tolérance MSE < 1e-7).

  ---


  🟪 PHASE 4 : Parallélisme & Multi-threading (The Speed)
  Objectif : Saisir tous les cœurs du CPU pour atteindre 30+ tokens/s.


   - [ ] 4.1 Thread Pool : Créer un pool de threads POSIX (pthread) statique.
   - [ ] 4.2 Row Partitioning : Diviser les matrices de sortie entre les threads.
   - [ ] 4.3 Slice Parallelism : Optionnel : lancer un thread par tranche (slice) pour tester le gain de latence.


  ✅ Validation (Tests)
   - Unit Test : test_thread_sync -> Vérifier qu'aucune condition de course (race condition) n'existe lors de l'accumulation finale.
   - Performance Test : Mesurer le temps de calcul avec 1, 2, 4, 8 threads et tracer la courbe de scalabilité.

  ---


  🟥 PHASE 5 : Interface & Tokenisation (The Shell)
  Objectif : Créer une application CLI capable de discuter avec l'utilisateur.


   - [ ] 5.1 Tokenizer C : Porter le tokenizer Qwen (BPE) en C (chargement du vocabulaire Tiktoken).
   - [ ] 5.2 Sampler : Implémenter le Greedy Sampling et le Top-P (Nucleus).
   - [ ] 5.3 Main Loop : La boucle de chat classique (Input -> Encode -> Predict -> Decode -> Display).


  ✅ Validation (Tests)
   - Unit Test : test_tokenizer_parity -> Vérifier qu'une phrase complexe donne les mêmes IDs qu'en Python.
   - End-to-End Test : Demander "Bonjour" au modèle et vérifier qu'il répond de manière cohérente.

  ---


  🚀 PHASE 6 : Optimisations Finales (The Excellence)
   - [ ] 6.1 AVX-512 Support : Ajouter les branches de code pour les processeurs de dernière génération.
   - [ ] 6.2 Cache Tuning : Ajuster la taille des buffers pour maximiser l'utilisation du cache L2/L3.
   - [ ] 6.3 Profile Analysis : Utiliser gprof ou valgrind pour traquer les derniers goulots d'étranglement.

  ---
