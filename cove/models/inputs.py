import torch

from cove.video import sample


def prepare(processor, family, example, settings, supervise=False):
    content, kwargs = [], {}
    if example["video"] is not None:
        frames, metadata = sample(
            example["video"], settings["frames"], settings["pixels"]
        )
        content.append({"type": "video"})
        kwargs = {
            "videos": [frames],
            "video_metadata": [metadata],
            "do_sample_frames": False,
        }
        if family == "qwen":
            # Qwen's video processor interprets these bounds across the temporal patch grid.
            kwargs["size"] = {
                "shortest_edge": 4096,
                "longest_edge": settings["pixels"] * len(frames),
            }
        if family in ("internvl", "molmo"):
            # Both processors resize onto a square vision grid. Preserve the source aspect ratio.
            import numpy as np

            _, h, w, _ = frames.shape
            side = max(h, w)
            frames = np.pad(
                frames,
                (
                    (0, 0),
                    ((side - h) // 2, side - h - (side - h) // 2),
                    ((side - w) // 2, side - w - (side - w) // 2),
                    (0, 0),
                ),
            )
            kwargs["videos"] = [frames]
        if family == "internvl":
            kwargs["size"] = {"height": 448, "width": 448}
    content.append({"type": "text", "text": example["prompt"]})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[text], return_tensors="pt", **kwargs)
    inputs.pop("video_metadata", None)
    if supervise:
        # Append the answer after the exact inference prefix. Prompt and visual tokens never carry loss.
        tokenizer = processor.tokenizer
        ids = tokenizer.encode(example["target"], add_special_tokens=False)
        ids.append(tokenizer.eos_token_id)
        suffix = torch.tensor([ids], dtype=inputs.input_ids.dtype)
        prefix = inputs.input_ids
        inputs["input_ids"] = torch.cat([prefix, suffix], dim=1)
        inputs["labels"] = torch.cat([torch.full_like(prefix, -100), suffix], dim=1)
        if settings["name"] == "paper":
            # The last prompt token predicts the first answer token. The pinned models
            # can omit vocabulary logits at all earlier, unsupervised positions.
            keep = suffix.shape[1] + 1
            inputs["logits_to_keep"] = keep
            inputs["labels"] = inputs["labels"][:, -keep:].contiguous()
        for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
            if key in inputs:
                extra = torch.full_like(suffix, int(key == "attention_mask"))
                inputs[key] = torch.cat([inputs[key], extra], dim=1)
    return inputs
