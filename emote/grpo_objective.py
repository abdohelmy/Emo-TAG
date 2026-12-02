"""Token-level GRPO objectives and group reward normalization."""

import torch
import torch.nn.functional as F


def token_logprobs_and_mask(
    model,
    full_inputs,
    prompt_len,
    completion_token_count,
):

    input_ids = full_inputs["input_ids"]
    attention_mask = full_inputs.get("attention_mask", None)

    outputs = model(**full_inputs)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)

    selected_logprobs = log_probs.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1),
    ).squeeze(-1)

    completion_mask = torch.zeros_like(selected_logprobs, dtype=torch.float32)

    # selected_logprobs[:, t] predicts input_ids[:, t + 1].
    # prompt_len is the number of tokens in the prompt input.
    # The first completion label is at input_ids[:, prompt_len],
    # so its log-prob is at selected_logprobs[:, prompt_len - 1].
    completion_start = max(int(prompt_len) - 1, 0)
    completion_end = min(
        completion_start + int(completion_token_count),
        completion_mask.shape[1],
    )
    completion_mask[:, completion_start:completion_end] = 1.0

    if attention_mask is not None:
        completion_mask = completion_mask * attention_mask[:, 1:].float()

    return selected_logprobs, completion_mask


def token_kl_from_logprobs(policy_logprobs, ref_logprobs, completion_mask, use_non_negative_kl=True):
    if use_non_negative_kl:
        log_ratio = ref_logprobs - policy_logprobs
        token_kl = torch.exp(log_ratio) - log_ratio - 1.0
    else:
        token_kl = policy_logprobs - ref_logprobs

    completion_len = completion_mask.sum().clamp(min=1.0)
    kl_mean = (token_kl * completion_mask).sum() / completion_len

    return token_kl, kl_mean


def compute_group_advantages(
    rewards,
    device,
    min_std=0.05,
    min_reward_range=0.02,
    adv_clip=None,
):
    """Normalize rewards within a prompt group, treating near ties as zero advantage."""
    rewards = torch.tensor(
        rewards,
        dtype=torch.float32,
        device=device,
    )

    if rewards.numel() == 0:
        return rewards, torch.zeros_like(rewards)
    if not bool(torch.isfinite(rewards).all().item()):
        raise ValueError(
            "GRPO rewards must all be finite; received "
            f"{rewards.detach().cpu().tolist()}."
        )

    if rewards.numel() < 2:
        # GRPO needs at least two completions for a relative comparison.
        # Returning zero avoids inventing a preference from a single sample.
        return rewards, torch.zeros_like(rewards)

    min_std = max(float(min_std), 1e-8)
    min_reward_range = max(float(min_reward_range), 0.0)
    if adv_clip is not None and float(adv_clip) < 0.0:
        raise ValueError("grpo.advantage_clip must be non-negative.")

    mean = rewards.mean()
    centered = rewards - mean
    std = rewards.std(unbiased=False)
    reward_range = rewards.max() - rewards.min()

    if reward_range.item() < min_reward_range:
        advantages = torch.zeros_like(rewards)
    else:
        advantages = centered / std.clamp_min(min_std)

        if adv_clip is not None:
            advantages = advantages.clamp(
                -float(adv_clip),
                float(adv_clip),
            )

    return rewards, advantages


def grpo_token_loss(
    current_logprobs,
    old_logprobs,
    completion_mask,
    advantage,
    clip_epsilon=0.2,
):
    """
    Token-level clipped GRPO/PPO-style objective.

    ratio_t = exp(log pi_current_t - log pi_old_t)
    loss_t = -min(ratio_t * A, clipped_ratio_t * A)
    """
    log_ratio = current_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)

    clipped_ratio = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    )

    adv = advantage.detach()

    unclipped = ratio * adv
    clipped = clipped_ratio * adv

    token_objective = torch.minimum(unclipped, clipped)
    token_loss = -token_objective

    completion_len = completion_mask.sum().clamp(min=1.0)
    loss = (token_loss * completion_mask).sum() / completion_len

    approx_ratio = ((ratio * completion_mask).sum() / completion_len).detach()
    clipped_fraction = (
        (((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).float() * completion_mask).sum()
        / completion_len
    ).detach()

    return loss, approx_ratio, clipped_fraction
