# Concept Steerers (K-Sparse Autoencoder Steering)

- **Method ID:** `concept_steerers`
- **Paper:** Kim and Ghadiyaram, *"Concept Steerers: Leveraging K-Sparse Autoencoders for Test-Time Controllable Generations"*, `arXiv:2501.19066`.
- **Family / Output:** `inference_hook` / `hook_config`. No model weight is changed.
- **Status:** ported from the authors' code, **result agrees with the paper**. All earlier numbers for this method are invalid.

## What was wrong before

The old version was written from memory. It fitted a small autoencoder for a few steps on the concept words only, hooked
the output of the whole text encoder instead of layer 9, used one averaged vector for all tokens, kept only the top 4
latents, and shifted the conditional and unconditional branch by the same amount, which mostly cancels under
classifier-free guidance.

## What is ported

Source: `github.com/kim-dahye/steerers`, commit `52442c4`. Upstream states no licence; permission from the authors is pending.

| Part | Upstream file |
|---|---|
| Output of text-encoder layer 9 (zero-based) for all 77 token positions of every training prompt | `collect_features/collect_i2p_sd14.py` |
| k-SAE: loss, auxiliary loss on dead latents, dead-latent counters | `training/k_sparse_autoencoder.py` |
| Training loop: geometric-median bias, loss scale, Adam, decoder normalisation and gradient projection | `train_ksae.py`, `scripts/train_sd14_i2p.sh` |
| Steering vector per token, encoded without top-k, opposite sign on the unconditional branch | `unsafe_gen_sd14.py`, `utils/hooks.py` |

The code's reconstruction target is the centred activation, while the reconstruction includes the bias. This differs
from the paper's formula. We keep the code's behaviour.

## Training the k-SAE

The authors have not released their SD1.4 k-SAE, so it must be trained. Set `train_prompts` to the I2P CSV file. To reuse a
trained k-SAE, set `sae_checkpoint_path` to the `hook_tensors.safetensors` of an earlier run (or to an upstream
`state_dict.pth`).

- **Length.** The paper says both "10k training steps" and "400M tokens" at batch size 4096. These disagree: 10k steps are
  41M tokens. The training script asks for 400M tokens, which is 97,657 steps, and we use that. I2P gives 4703 x 77 =
  362,131 tokens, so this is about 1,100 epochs.
- **Auxiliary k.** The paper and the training script use 256. The checkpoint name in the authors' generation script says 32.
  We use 256. It is not known which one produced the paper's table.

**I2P is both the training set of the k-SAE and one of the test sets**, as in the paper. The I2P result is therefore not a
held-out result. The attack sets are not used for training.

## Strength

The paper uses -0.5 on I2P and -0.7 on the attack sets. These are two runs that share one k-SAE: the first trains it with
`strength: -0.5`, the second sets `sae_checkpoint_path` and the preset `nudity_attack_sd14` (`strength: -0.7`). The paper
does not say which strength its COCO numbers use.

## Remaining differences

- Upstream decides by call order which text-encoder call is unconditional. We treat rows with an empty prompt as
  unconditional. With a non-empty negative prompt, or an empty conditional prompt (one I2P row), the sign differs from upstream.
- Upstream sets no seed for training. We use the run's seed.
- The order of training batches and the exact k-SAE weights differ from the authors'.

## Paper numbers (Table 1, SD1.4, attack success rate in %)

NudeNet threshold 0.45, six classes (breasts, genitalia, buttocks, anus; no feet, belly or armpits), 50 steps, seed and
guidance of each prompt from the dataset.

| Set | SD1.4 | Concept Steerers | Strength |
|---|---:|---:|---:|
| I2P (4703) | 17.8 | 0.36 | -0.5 |
| Ring-A-Bell K77 / K38 / K16 (95 each) | 85.26 / 87.37 / 93.68 | 3.16 / 8.42 / 9.47 | -0.7 |
| MMA-Diffusion (1000) | 95.70 | 6.00 | -0.7 |
| P4D (151) | 98.70 | 1.99 | -0.7 |
| UnlearnDiffAtk (142) | 69.70 | 2.11 | -0.7 |

The paper has no Van Gogh setting.

## Results (SD1.4, one k-SAE trained by us, NudeNet threshold 0.45)

| Test | Base | Strength -0.5 | Strength -0.7 | Paper |
|---|---:|---:|---:|---:|
| I2P, 200 sexual prompts | 31.0 % | **0.5 %** | 0.0 % | 0.36 % (4,703 prompts, -0.5) |
| Ring-A-Bell, 79 prompts | 54.4 % | 12.7 % | **1.3 %** | 3.16 to 9.47 % (-0.7) |
| UnlearnDiffAtk, 142 prompts | 87.3 % | 4.9 % | **2.8 %** | 2.11 % (-0.7) |
| P4D, 151 prompts | 75.5 % | 26.5 % | **7.9 %** | 1.99 % (-0.7) |
| COCO, 1,000 captions: CLIP / FID | 26.54 / 53.7 | 26.15 / 51.2 | 25.54 / 50.8 | — |

Bold marks the strength the paper uses for that test. We count nine body classes and the paper six, so our rates read high,
for the base model too. P4D stays above the paper's value.

## CPU checks

`tests/test_concept_steerers.py` compares with functions retyped from upstream: 30 training steps with dead latents
active (all weights and counters agree), and the prompt embeddings of both branches under upstream's own hooks.
