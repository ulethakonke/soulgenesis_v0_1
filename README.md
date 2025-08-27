# SoulGenesis v0.1 — Cellular Automata (CA) Compression Prototype

This is a minimal, hackable prototype to explore **SoulGenesis** as *the shortest generative theory* of data.

We start with **Phase 0: Symbolic Generators** — classic **Cellular Automata** (CA). The idea:
- Data = pattern evolved by a small rule from a tiny seed.
- Compression = store only the seed + the rule (either **known** or **learned**).
- Decompression = run the rule forward to regenerate the full pattern.

Two modes included:
1. **Lossless (Known Rule):** Game of Life exact evolution (seed + steps + known rule).
2. **Learned Rule (Neural CA):** Train a tiny CNN `CARuleNet` that reproduces the rule dynamics. Compression = seed + network weights.

---

## Quick Start

```bash
# (recommended) create a venv
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate

pip install -r requirements.txt

# run demo: generate CA data, "compress" and reconstruct
python sg_ca.py --mode demo_known_rule --size 64 --steps 128 --density 0.08

# train a neural rule-learner on generated Life trajectories
python sg_ca.py --mode train_rule --size 64 --steps 128 --density 0.15 --epochs 3

# evaluate learned rule for compression/reconstruction
python sg_ca.py --mode demo_learned_rule --size 64 --steps 128 --density 0.08 --weights ./checkpoints/rule_net.pt
```

Outputs will be saved under `./out` and model weights under `./checkpoints`.

> Note: This repo is educational. It's intentionally compact and clear so you can riff on it.
> For large-scale experiments, expect to add proper logging, datasets, and evaluation metrics.

---

## Design Sketch

**Dual-layer seed (planned):**
- `fractal_code` — macro/skeleton generator (Phase 1)
- `latent_vector z` — dynamic perturbation schedule guiding growth (Phase 2)

**Phase 0 focus (this repo):** Symbolic dynamics → exact/lossless compression via *seed + rule*. We also include a *learned rule* to explore "theory as weights".

---

## Files

- `sg_ca.py` – main script (simulate CA, learn rule, evaluate compression).
- `sg_fractal_stub.py` – placeholder for Phase 1 (IFS-based macro generator).
- `requirements.txt` – deps (numpy, torch, pillow, tqdm).
- `LICENSE` – MIT.
- `README.md` – this file.

---

## Conceptual Metrics

- **Compression ratio (CR):** `CR = uncompressed_bits / compressed_bits`  
  - `uncompressed_bits ≈ size * size * steps` (binary frames)
  - `compressed_bits ≈ bits(seed) + bits(rule)`
- **Reconstruction fidelity:** exact match rate for known rule; IoU / accuracy for learned rule.
- **Generalization:** does one learned rule handle many seeds?

---

## Next Steps (beyond this repo)

- Phase 1: Add **fractal IFS** macro-structure + neural residuals.
- Phase 2: Introduce **perturbation schedules** to guide growth (z(t)).
- Phase 3: Multimodal universal decoder (tensor networks / transformers).
- Semantic mode: compress meaning (concept prompts) with generative reconstruction.

---

## License

MIT — do anything, but please keep attribution.
