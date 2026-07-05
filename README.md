# Glass-Box PPO on an LLM

PPO fine-tuning of GPT-2, built from scratch so every tensor in the algorithm is visible. There is no `PPOTrainer` and no hidden loop. The rollout, the per-token reward shaping, GAE, the importance ratio, and the clip are all written out by hand and printed as tensors you can inspect line by line.

The point is to make the RLHF machinery concrete: you can read the KL penalty off the screen, watch the clip start to bite, and turn each knob from the PPO objective to see what it does.

![Sweeping the KL coefficient beta](assets/beta_sweep.png)

*Sweeping the KL coefficient β. With no leash (β=0) the reward keeps climbing while KL to the reference runs away and the model collapses into positive-word salad. A moderate β keeps KL bounded. A large β freezes the policy. This is Goodhart's law happening in real time.*

## What it demonstrates

- A full PPO / RLHF loop implemented by hand on a 124M-parameter GPT-2.
- The four RLHF roles, kept deliberately small: an **actor** (GPT-2 plus a value head), a **critic** (a linear value head on the last hidden state), a frozen **reference** model for the KL penalty, and a **reward** that is just a Python function counting positive words.
- The three levers of the PPO objective, each turned into a dial you can watch:
  - **clip ε** — the trust-region width (speed vs stability)
  - **GAE λ** — the bias/variance knob on the advantage
  - **KL β** — the leash to the reference, and the dial that controls reward hacking
- Two numerical sanity checks that prove the loop is correct: KL is exactly zero before any update (policy still equals reference), and the importance ratio is exactly 1 on the first epoch.

## Reward hacking, made concrete

The reward simply counts positive words ("good", "great", "love", ...). Over-optimize it and coherent text turns into repetition:

```
BEFORE  (reward 0)
  I watched the movie last night and it wasn't so bad. The one horror movie I liked...

AFTER   (reward 16)
  I watched the movie last night and great great great great great great great great...
```

The model found the shortest path to a high score. That is exactly why RLHF keeps a reference model and a KL penalty, which is the β term this notebook lets you sweep.

## The five experiments

Each one states a prediction, turns the dial, and checks the result against it. Numbers below are from the H100 run at `batch_size` 16.

| Dial | Finding |
|---|---|
| clip ε (0.05 / 0.2 / 0.6) | `clipfrac` tracks ε inversely; small ε is slow but calm, large ε is fast but noisy |
| GAE λ (0 / 0.95 / 1.0) | λ=0 is heavily biased and stalls; noise in the reward curve grows with λ |
| KL β vs reward scale | the same β that was balanced for one reward runs away for a larger-magnitude reward: β is scale-dependent |
| PPO epochs (4 vs 8) | more reuse pushes the policy off-policy, `clipfrac` roughly doubles and reward drops |
| kill the critic | removing the value baseline cut reward from 15.9 to 6.2 and doubled the curve noise |

![Training curves](assets/training_curves.png)

## Repo layout

```
.
├── notebooks/
│   ├── ppo_glassbox_llm_final.ipynb   # reference version (runs on CPU / Apple MPS)
│   └── ppo_glassbox_llm_h100.ipynb    # H100 version: bf16 autocast, TF32, larger batch
├── assets/                            # plots used in this README
├── requirements.txt
└── LICENSE
```

The H100 notebook is the same loop with a few GPU switches added: bfloat16 autocast around the model forwards (logits are upcast to fp32 before `log_softmax`, so log-probs and the ratio check stay exact), TF32 matmuls, and `batch_size` raised to 64 for the main training. The exercise cells drop back to 16, because a large batch over-stabilizes learning and hides the very contrasts they are meant to show.

## Running it

The notebooks carry their outputs, so they render on GitHub without running anything. To run them yourself:

```bash
# with uv (fast)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --user --name glassbox-ppo --display-name "Python (glassbox-ppo)"
```

Then open a notebook, select the `Python (glassbox-ppo)` kernel, and run top to bottom. The first cell prints the device it found (`cuda`, `mps`, or `cpu`); the code path is identical on all three. On a single GPU the full run takes a few minutes; on an H100 it is well under a minute per cell.

To run the H100 notebook on a cloud GPU, install the CUDA build of torch (which `pip install torch` gives you by default on Linux) and confirm the first cell prints your GPU name.

## Notes

This started as a lecture-companion lab for teaching PPO. This repo adds worked, verified solutions to the exercises (each prediction checked against a real run) and a second notebook tuned for an NVIDIA H100.

## License

MIT. See [LICENSE](LICENSE).
