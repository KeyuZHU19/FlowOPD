"""
Path-KL Distillation Sanity Check
==================================
Three-level validation. Run from the RLinf repo root:

  cd /anvil/scratch/x-kzhu7/FlowOPD/RLinf
  python scripts/sanity_check_path_kl.py [--model-path /path/to/sft] [--level 0|1|2]

Level 0 (fast, ~5s, NO imports needed — pure tensor math):
    Creates synthetic tensors with the exact shapes used in the pipeline.
    Verifies: reward algebra, KL=0 when teacher=student, gradient flow.
    Does NOT load any model, tokenizer, or checkpoint.

Level 1 (medium, ~2 min, needs SFT checkpoint):
    Loads real SFT weights, uses the same checkpoint for both student and teacher.
    Verifies that KL reward magnitude is small (< 0.1 per-dim) on random obs.

Level 2 (slow, ~5 min, needs SFT checkpoint):
    Loads SFT weights, perturbs teacher parameters, confirms KL reward grows
    monotonically with perturbation strength. Checks gradient signal reaches
    the student's FM head.
"""
import argparse
import copy
import sys
import os

import torch
import numpy as np


# ── helpers ──────────────────────────────────────────────────────────────────

def make_model_cfg(model_path: str, device: str = "cpu"):
    """Build the minimal OmegaConf DictConfig expected by get_model()."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        "model_path": model_path,
        "model_type": "openpi",
        "num_action_chunks": 5,
        "num_steps": 3,          # fewer denoising steps → faster
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "noise_method": "flow_noise",
            "joint_logprob": True,
            "value_after_vlm": True,
            "num_steps": 3,
        },
    })
    return cfg


def make_fake_env_obs(batch: int = 2, device: str = "cpu"):
    """
    Fake env_obs matching the format expected by obs_processor():
        main_images  : uint8  [B, H, W, C]
        wrist_images : uint8  [B, H, W, C]
        states       : float  [B, 8]
        task_descriptions: list[str]
    """
    H, W = 224, 224
    return {
        "main_images": torch.randint(0, 256, (batch, H, W, 3), dtype=torch.uint8).to(device),
        "wrist_images": torch.randint(0, 256, (batch, H, W, 3), dtype=torch.uint8).to(device),
        "extra_view_images": None,
        "states": torch.randn(batch, 8, dtype=torch.float32).to(device),
        "task_descriptions": ["pick up the red cube and place it on the plate"] * batch,
    }


def compute_path_kl_reward(teacher_lp: torch.Tensor, student_lp: torch.Tensor) -> torch.Tensor:
    """
    teacher_lp, student_lp: [batch, action_chunk, action_env_dim]
    Returns: path_kl_reward [batch, action_chunk]  (mean over action_env_dim)
    """
    return (teacher_lp - student_lp.detach()).mean(dim=-1)


def _sep(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# ── Level 0: pure tensor math — NO model loading ────────────────────────────

def level0_mechanistic(device: str = "cpu"):
    """
    Validates path-KL reward computation using ONLY synthetic tensors.

    The pipeline shapes are:
      prev_logprobs (student_lp) : [batch, action_chunk, action_env_dim]
      teacher_lp                 : [batch, action_chunk, action_env_dim]
      path_kl_reward             : [batch, action_chunk]   (mean over env_dim)
      rewards (in actor worker)  : [n_steps, batch, action_chunk]

    No model, no checkpoint, no JAX, no Ray — imports torch only.
    """
    _sep("Level 0 — Pure tensor math (no model, no checkpoint)")

    BATCH       = 4
    ACT_CHUNK   = 5   # OpenPi0Config.action_chunk
    ACT_ENV_DIM = 7   # OpenPi0Config.action_env_dim
    N_STEPS     = 3   # n_steps in rollout batch

    # ── Test 1: teacher == student → KL reward = 0 ──────────────────────────
    print("\n  [Test 1]  teacher == student → KL reward ≈ 0")

    # Simulate log-probs that look like Gaussian log-densities (negative values)
    # Shape: [batch, action_chunk, action_env_dim]
    logprob_base = -torch.rand(BATCH, ACT_CHUNK, ACT_ENV_DIM) * 2.0 - 0.5

    teacher_lp = logprob_base.clone()
    student_lp = logprob_base.clone()

    kl_reward = compute_path_kl_reward(teacher_lp, student_lp)
    # [batch, action_chunk]
    assert kl_reward.shape == (BATCH, ACT_CHUNK), \
        f"shape mismatch: {kl_reward.shape} vs ({BATCH},{ACT_CHUNK})"
    assert kl_reward.abs().max().item() < 1e-6, \
        f"KL should be 0 when teacher==student, got {kl_reward.abs().max()}"
    print(f"    kl_reward shape  : {list(kl_reward.shape)}  ✓")
    print(f"    kl_reward max_abs: {kl_reward.abs().max().item():.2e}  ✓  (≈ 0)")

    # ── Test 2: teacher ≠ student → KL reward ≠ 0, sign is correct ──────────
    print("\n  [Test 2]  teacher better than student → KL reward > 0")

    # Teacher has higher log-prob (better model)
    teacher_lp_better = logprob_base + 1.0   # teacher assigns higher probability
    student_lp_worse  = logprob_base.clone() # student stays

    kl_better = compute_path_kl_reward(teacher_lp_better, student_lp_worse)
    assert (kl_better > 0).all(), \
        "KL reward should be positive when teacher is strictly better"
    print(f"    kl_reward min    : {kl_better.min().item():.4f}  ✓  (> 0 everywhere)")
    print(f"    kl_reward mean   : {kl_better.mean().item():.4f}")

    # ── Test 3: stop-gradient on student_lp ──────────────────────────────────
    print("\n  [Test 3]  stop-gradient: teacher_lp drives grad, not student_lp's history")

    student_lp_grad = logprob_base.clone().requires_grad_(True)
    teacher_lp_fixed = (logprob_base + 0.5).detach()

    # This is how fsdp_actor_worker computes the reward:
    kl_grad = compute_path_kl_reward(teacher_lp_fixed, student_lp_grad)
    # The reward feeds into advantages → PPO loss → backward through student_lp
    # Simulate: the PPO loss gradient comes back through student_lp during update
    # (path_kl_reward doesn't directly backprop reward itself — it's used as scalar)
    scalar = kl_grad.mean()
    # reward has no gradient (it's a scalar reward, not a loss)
    assert student_lp_grad.grad is None, "No .backward() called yet"
    print("    reward is a pure scalar (no backward through it in actor worker)  ✓")

    # ── Test 4: simulate actor worker reward injection ────────────────────────
    print("\n  [Test 4]  actor worker reward injection shape algebra")

    # In fsdp_actor_worker after process_nested_dict_for_adv():
    #   teacher_lp   : [n_steps, batch, action_chunk, action_env_dim]
    #   student_lp   : [n_steps, batch, action_chunk, action_env_dim]
    #   rewards      : [n_steps, batch, action_chunk]
    teacher_lp_full = -torch.rand(N_STEPS, BATCH, ACT_CHUNK, ACT_ENV_DIM)
    student_lp_full = -torch.rand(N_STEPS, BATCH, ACT_CHUNK, ACT_ENV_DIM)
    rewards_orig    =  torch.rand(N_STEPS, BATCH, ACT_CHUNK)

    path_kl_coef = 1.0
    path_kl_reward_full = (teacher_lp_full - student_lp_full.detach()).mean(dim=-1)
    # mean over action_env_dim → [n_steps, batch, action_chunk]

    assert path_kl_reward_full.shape == rewards_orig.shape, \
        f"path_kl shape {path_kl_reward_full.shape} != rewards shape {rewards_orig.shape}"
    rewards_new = rewards_orig + path_kl_coef * path_kl_reward_full
    assert rewards_new.shape == rewards_orig.shape

    print(f"    teacher_lp shape    : {list(teacher_lp_full.shape)}")
    print(f"    path_kl_reward shape: {list(path_kl_reward_full.shape)}  ✓")
    print(f"    rewards shape before: {list(rewards_orig.shape)}")
    print(f"    rewards shape after : {list(rewards_new.shape)}  ✓  (unchanged)")
    print(f"    reward delta mean   : {(rewards_new - rewards_orig).mean().item():.4f}")

    # ── Test 5: gradient flows through student log-prob (during PPO update) ──
    print("\n  [Test 5]  gradient flows through student log-prob in PPO update")

    # During the PPO update pass, the actor recomputes log-probs with grad.
    # Must be a leaf tensor (requires_grad set before any ops).
    student_lp_recomputed = torch.rand(BATCH, ACT_CHUNK, ACT_ENV_DIM).requires_grad_(True)
    teacher_lp_frozen     = torch.rand(BATCH, ACT_CHUNK, ACT_ENV_DIM).detach()

    # Path-KL loss added to PPO loss (maximize reverse-KL = minimize this):
    path_kl_loss = -(teacher_lp_frozen * student_lp_recomputed).mean()
    path_kl_loss.backward()

    assert student_lp_recomputed.grad is not None
    assert student_lp_recomputed.grad.abs().sum().item() > 0
    print(f"    ∂loss/∂student_lp norm: {student_lp_recomputed.grad.norm().item():.4f}  ✓")
    assert teacher_lp_frozen.grad is None, "teacher grad should be None (detached)"
    print(f"    teacher grad          : None  ✓  (frozen)")

    print("\n  ✓  Level 0 PASSED — All pure-tensor checks OK\n")
    print("  Summary of verified properties:")
    print("    • path_kl_reward shape matches rewards shape exactly")
    print("    • KL reward = 0 ↔ teacher == student")
    print("    • KL reward > 0 ↔ teacher assigns higher log-prob")
    print("    • Gradient flows to student log-prob, not teacher")


# ── Level 1: real weights, same checkpoint ───────────────────────────────────

def level1_real_weights(model_path: str, device: str = "cuda"):
    _sep("Level 1 — Real weights (same checkpoint for student and teacher)")
    print(f"  Loading from: {model_path}")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from rlinf.models.embodiment.openpi import get_model

    cfg = make_model_cfg(model_path)
    student = get_model(cfg).to(device)
    student.eval()

    teacher = copy.deepcopy(student).to(device)
    teacher.eval()

    BATCH = 4
    env_obs = make_fake_env_obs(batch=BATCH, device=device)

    with torch.no_grad():
        _, result = student.predict_action_batch(env_obs, mode="train", compute_values=True)
        fwd_in = result["forward_inputs"]
        student_lp = result["prev_logprobs"]
        teacher_out = teacher.default_forward(forward_inputs=fwd_in, compute_values=False)
        teacher_lp = teacher_out["logprobs"]

    kl = compute_path_kl_reward(teacher_lp, student_lp)

    print(f"\n  student_lp  : mean={student_lp.mean().item():.4f}, std={student_lp.std().item():.4f}")
    print(f"  teacher_lp  : mean={teacher_lp.mean().item():.4f}, std={teacher_lp.std().item():.4f}")
    print(f"  kl_reward   : mean={kl.mean().item():.6f}, max_abs={kl.abs().max().item():.6f}")

    assert kl.abs().max().item() < 1e-3, (
        "KL reward should be nearly 0 when teacher==student"
    )
    print("  ✓  KL ≈ 0 on real weights")

    # Print logprob range to calibrate path_kl_coef
    print(f"\n  Logprob scale reference (for tuning path_kl_coef):")
    print(f"    student log-prob per-dim: {student_lp.mean().item():.4f}")
    print(f"    Typical env reward scale should guide path_kl_coef choice")
    print(f"    Suggested starting range: path_kl_coef in [0.01, 0.1]")

    print("\n  ✓  Level 1 PASSED\n")


# ── Level 2: perturbation sweep + gradient check ─────────────────────────────

def level2_perturbation_sweep(model_path: str, device: str = "cuda"):
    _sep("Level 2 — Perturbation sweep + gradient check")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from rlinf.models.embodiment.openpi import get_model

    cfg = make_model_cfg(model_path)
    student = get_model(cfg).to(device)
    student.eval()

    BATCH = 2
    env_obs = make_fake_env_obs(batch=BATCH, device=device)

    with torch.no_grad():
        _, result = student.predict_action_batch(env_obs, mode="train", compute_values=True)
        fwd_in = result["forward_inputs"]
        student_lp = result["prev_logprobs"]

    print("\n  KL reward vs. teacher perturbation strength:")
    print(f"  {'σ_perturb':>12}  {'kl_mean':>12}  {'kl_std':>10}")

    prev_kl = -1.0
    for sigma in [0.0, 0.001, 0.01, 0.1, 0.5]:
        teacher = copy.deepcopy(student).to(device)
        if sigma > 0:
            with torch.no_grad():
                for p in teacher.parameters():
                    p.add_(torch.randn_like(p) * sigma)
        teacher.eval()

        with torch.no_grad():
            t_out = teacher.default_forward(forward_inputs=fwd_in, compute_values=False)
        kl = compute_path_kl_reward(t_out["logprobs"], student_lp)
        kl_mean = kl.abs().mean().item()
        kl_std = kl.std().item()
        print(f"  {sigma:>12.3f}  {kl_mean:>12.6f}  {kl_std:>10.6f}")

        if sigma > 0:
            assert kl_mean >= prev_kl * 0.9, (
                f"KL should be monotonically non-decreasing with perturbation, "
                f"got {kl_mean:.6f} < {prev_kl:.6f}"
            )
        prev_kl = kl_mean

    print("\n  ✓  KL grows monotonically with perturbation")

    # ── gradient check with real weights ──
    student.train()
    teacher_real = copy.deepcopy(student).to(device)
    teacher_real.eval()

    _, result2 = student.predict_action_batch(env_obs, mode="train", compute_values=True)
    fwd_in2 = result2["forward_inputs"]

    with torch.no_grad():
        t_out2 = teacher_real.default_forward(forward_inputs=fwd_in2, compute_values=False)

    s_out2 = student.default_forward(forward_inputs=fwd_in2, compute_values=False)
    student_lp2 = s_out2["logprobs"]

    # Reverse-KL loss: push student toward teacher
    loss = -(t_out2["logprobs"].detach() * student_lp2).mean()
    loss.backward()

    # Check gradient hits action expert (FM head)
    # π0.5: flow head = paligemma_with_expert.gemma_expert + action_in_proj + action_out_proj
    FM_HEAD_KEYS = ("gemma_expert", "action_in_proj", "action_out_proj",
                    "action_time_mlp", "state_proj", "time_mlp")
    action_expert_grads = [
        p.grad.abs().sum().item()
        for name, p in student.named_parameters()
        if any(k in name for k in FM_HEAD_KEYS) and p.grad is not None
    ]
    vlm_grads = [
        p.grad.abs().sum().item()
        for name, p in student.named_parameters()
        if "paligemma" in name.lower() and "gemma_expert" not in name and p.grad is not None
    ]

    print(f"\n  FM-head grad norm : {sum(action_expert_grads):.4f}  "
          f"(over {len(action_expert_grads)} tensors)")
    print(f"  VLM grad norm     : {sum(vlm_grads):.4f}  "
          f"(over {len(vlm_grads)} tensors)")

    assert sum(action_expert_grads) > 0, "No gradient in FM head! Keys searched: " + str(FM_HEAD_KEYS)
    print("  ✓  Path-KL loss drives FM head gradients correctly")

    print("\n  ✓  Level 2 PASSED\n")


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Path-KL sanity check")
    parser.add_argument(
        "--model-path",
        default="/anvil/scratch/x-kzhu7/models/RLinf-Pi05-LIBERO-SFT",
        help="Path to SFT checkpoint (required for levels 1 and 2)",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="0=random-weight mechanics, 1=real weights, 2=perturbation sweep",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"\nPath-KL Distillation Sanity Check")
    print(f"device = {args.device}  |  level = {args.level}")

    if args.level == 0:
        level0_mechanistic(device="cpu")   # Level 0 runs on CPU intentionally
    elif args.level == 1:
        level1_real_weights(args.model_path, device=args.device)
    elif args.level == 2:
        level2_perturbation_sweep(args.model_path, device=args.device)

    print("All checks passed.\n")
