import json
import tempfile
from pathlib import Path

from cove.controls.pad_video import pad
from cove.controls.reorder_segments import reorder
from cove.controls.rotate_options import rotations
from cove.data import asset_root
from cove.editing.layers import render_layers
from cove.editing.replace_text import transfer_anchor
from cove.video import decode, encode


def edit(args):
    root = asset_root(args)
    data = root / "data"
    row = json.loads(Path(args.spec).read_text())
    task, settings = row["task"], row["edit"]
    output = (data / args.output).resolve()
    if not output.is_relative_to(data) or output == data:
        raise ValueError("Choose a new directory under data/")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = data / row["original"]["clip"]
    if not original.is_file():
        raise FileNotFoundError(original)
    view = row.setdefault("edited", {})
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        if task == "rotate_options":
            view["clip"] = row["original"]["clip"]
            view["answer"] = row["original"]["answer"]
            settings["positions"] = [
                opts.index(answer)
                for _, opts, answer in rotations(row["options"], view["answer"])
            ]
        else:
            view["clip"] = str((output / "edited.mp4").relative_to(data))
            if task in ("remove_object", "recolor_object", "change_material"):
                if settings.get("generate"):
                    from cove.editing.generate import generate_layers

                    background, foreground, edited = generate_layers(
                        original, stage, row
                    )
                    row["original"]["clip"] = str(
                        (output / "sequence/input_video.mp4").relative_to(data)
                    )
                else:
                    background = data / settings["background"]
                    foreground = edited = None
                    if task != "remove_object":
                        foreground = data / settings["foreground"]
                        edited = data / settings["edited_foreground"]
                frames = render_layers(background, foreground, edited)
                fps = settings["fps"]
            elif task == "replace_text":
                if settings.get("generate"):
                    from cove.editing.generate import generate_text

                    settings, passed = generate_text(original, data, stage, row)
                    row["edit"]["anchor_passed"] = passed
                frames, fps = transfer_anchor(original, data, settings)
            else:
                frames, fps = decode(original)
                if task == "pad_video":
                    refs = row["original"]["answer"]
                    if not isinstance(refs[0], list):
                        refs = [refs]
                    frames, view["answer"] = pad(
                        frames, fps, refs, settings.get("fraction", 0.05)
                    )
                    settings["prefix_seconds"] = view["answer"][0][0] - refs[0][0]
                elif task == "reorder_segments":
                    frames, view["answer"] = reorder(
                        frames,
                        fps,
                        settings["segments"],
                        settings["order"],
                        settings["answers"],
                    )
                else:
                    raise ValueError(f"Unsupported intervention {task}")
            if "answer" not in view:
                raise ValueError("Semantic edits require an annotated edited answer")
            encode(stage / "edited.mp4", frames, fps)
        (stage / "pairs.jsonl").write_text(json.dumps(row) + "\n")
        stage.rename(output)
    print(output / "pairs.jsonl")
