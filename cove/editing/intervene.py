import json
import tempfile
from pathlib import Path

from cove.controls.pad_video import pad
from cove.controls.reorder_segments import reorder
from cove.controls.rotate_options import rotations
from cove.data import asset_root, validate_pair
from cove.editing.layers import render_layers
from cove.editing.replace_text import transfer_anchor
from cove.video import decode, encode


def edit(args):
    print(apply_edit(asset_root(args), args.spec, args.output))


def apply_edit(root, spec, destination):
    """Render a specification and return its paired manifest under data/."""
    data = (root / "data").resolve()
    row = json.loads(Path(spec).read_text())
    task, settings = row["task"], row["edit"]
    output = (data / destination).resolve()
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
            options = row["original"].get("options", row.get("options"))
            if not options:
                raise ValueError("Rotation needs source answer options")
            view["options"] = options
            settings["positions"] = [
                opts.index(answer)
                for _, opts, answer in rotations(options, view["answer"])
            ]
        else:
            view["clip"] = str((output / "edited.mp4").relative_to(data))
            if task in ("remove_object", "recolor_object", "change_material"):
                if settings.get("generate"):
                    from cove.editing.generate import generate_layers

                    layer_settings = dict(settings)
                    for key in ("tracking_masks", "edited_reference"):
                        if layer_settings.get(key):
                            layer_settings[key] = data / layer_settings[key]
                    background, foreground, edited = generate_layers(
                        original, stage, {**row, "edit": layer_settings}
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
                    if not passed:
                        row["cohort"] = "raw"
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
            validate_pair(row)
            encode(stage / "edited.mp4", frames, fps)
        if task == "rotate_options":
            validate_pair(row)
        (stage / "pairs.jsonl").write_text(json.dumps(row) + "\n")
        stage.rename(output)
    return output / "pairs.jsonl"
