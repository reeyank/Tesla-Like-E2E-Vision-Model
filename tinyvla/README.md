# TinyVLA: a vision-language-action driving model, trained from scratch

A robot sees a bird's-eye camera image, reads an instruction like
*"drive to the blue circle"*, and outputs steering and throttle. It must also
steer around the other landmarks. Every part is written from scratch and
trains on a MacBook.

![TinyVLA rollouts](outputs/rollouts.gif)

*This was the warm-up for the main project in this repo. See the [top-level README](../README.md).*

```
cd tinyvla
uv run python collect.py     # 1. collect expert demonstrations   (~30s)
uv run python train.py       # 2. train the model from random init
uv run python eval.py        # 3. let it drive in unseen scenes, save outputs/rollouts.gif
```

## The pipeline, and how it maps to real systems

| Step | Here | In real self-driving / robotics |
|---|---|---|
| World | `world.py`: 2D arena, unicycle dynamics, egocentric bird's-eye view camera | CARLA / real streets; cameras fused into a bird's-eye view (Tesla, Wayve) |
| Teacher | Scripted planner with privileged state (`expert_action`) | Human drivers, teleoperators, or a privileged-state planner |
| Data | `collect.py`: (image, instruction, action) triples | Fleet logs, teleop datasets (Open X-Embodiment, nuPlan) |
| Tokenizer | Word-level vocabulary of about 25 words | BPE / SentencePiece over 32k–256k tokens |
| Vision encoder | 8×8 patch embedding (a mini ViT) | Pretrained ViT / SigLIP / DINOv2 |
| Backbone | 4-layer transformer, about 1M parameters | LLM or VLM backbone, 1B–55B parameters |
| Action head | Predicts the next 4 actions (an *action chunk*) with an L1 loss | ACT, diffusion or flow-matching heads (π0), discretized action tokens (RT-2) |
| Training | Behavior cloning (supervised imitation) | Same, plus RL fine-tuning and data from interventions |
| Eval | Closed-loop success rate in unseen scenes, plus a language ablation | Closed-loop simulation, then shadow mode, then real-world testing |

## Concepts worth understanding

1. **Covariate shift.** A cloned policy makes small errors, ends up in states the
   expert never visited, and errors compound. The fix used here is DART-style
   noise injection: execute noisy actions while recording the expert's clean
   corrections, so the data includes recoveries. Try `noisy_frac=0` in
   `collect.py` and watch closed-loop success drop.
2. **Offline loss ≠ driving ability.** Validation L1 measures single-step
   imitation. Only closed-loop rollouts measure whether the model actually works.
3. **Grounding.** `eval.py` reruns the model with the instruction blanked. If
   success falls to about chance (~25%), the model really reads the language.
4. **Action chunking.** Predicting several future actions gives smoother,
   more committed behavior than predicting one action at a time.

## Experiments to try next

- Add moving obstacles (other "cars") and stack 2–3 frames as input so the model can perceive velocity.
- Use compositional instructions like "go to the red square, then the green circle", which need memory.
- Swap the L1 head for a diffusion or flow-matching head (the π0-style approach), which handles multimodal choices like "go left or right around".
- Hold out a color-shape combination entirely from training and test zero-shot generalization.
- Scale up parameters, data and compute together and plot the scaling curve.
- Graduate to a real simulator (MetaDrive, CARLA, highway-env) or a real arm with LeRobot.
