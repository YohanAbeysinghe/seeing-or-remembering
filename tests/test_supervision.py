import pytest

torch = pytest.importorskip("torch")


class Batch(dict):
    __getattr__ = dict.__getitem__


class Processor:
    eos_token_id = 6

    @property
    def tokenizer(self):
        return self

    def apply_chat_template(self, messages, **kwargs):
        assert messages[0]["content"] == [{"type": "text", "text": "Which?"}]
        return "prefix"

    def __call__(self, **kwargs):
        assert not any(
            k in kwargs for k in ("videos", "pixel_values", "video_metadata")
        )
        return Batch(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            attention_mask=torch.ones((1, 4), dtype=torch.long),
        )

    def encode(self, target, add_special_tokens):
        assert target == "A"
        return [5]


def test_same_loss_and_gradient_after_prompt_logits_are_omitted():
    from cove.models.inputs import prepare

    example = {"video": None, "prompt": "Which?", "target": "A"}
    pilot = prepare(Processor(), "internvl", example, {"name": "pilot"}, supervise=True)
    paper = prepare(Processor(), "internvl", example, {"name": "paper"}, supervise=True)
    keep = paper["logits_to_keep"]
    assert keep == 3 and paper["labels"].tolist() == [[-100, 5, 6]]
    torch.testing.assert_close(pilot["input_ids"], paper["input_ids"])
    logits = torch.arange(42.0).reshape(1, 6, 7).requires_grad_()

    def causal_loss(values, labels):
        return torch.nn.functional.cross_entropy(
            values[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1)
        )

    before = causal_loss(logits, pilot["labels"])
    after = causal_loss(logits[:, -keep:], paper["labels"])
    torch.testing.assert_close(before, after)
    torch.testing.assert_close(
        torch.autograd.grad(before, logits)[0], torch.autograd.grad(after, logits)[0]
    )
