"""Create a task in YOUR OWN CVAT from an ALCE package: the image plus its YOLO pre-label boxes.

This file is copied as `cvat_import.py` into the zip that the public ALCE demo hands out. It runs
on the visitor's computer, next to a CVAT server they run themselves, and needs only the CVAT SDK
(no ALCE install):

    pip install cvat-sdk          # pick the version that matches your CVAT server, e.g. 2.74.1
    python cvat_import.py --user <your CVAT user name> [--host http://localhost:8080]

The password is asked in the terminal and only sent to the CVAT host given above.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path
from xml.etree import ElementTree

PACKAGE_DIRECTORY = Path(__file__).resolve().parent


def read_package(directory: Path) -> tuple[list[str], Path, list[tuple[str, list[float]]]]:
    """Labels, image path and rectangles (label, [xtl, ytl, xbr, ybr]) of annotations.xml."""
    tree = ElementTree.parse(directory / "annotations.xml")
    labels = [name for label in tree.iter("label") if (name := label.findtext("name"))]
    image = next(tree.iter("image"))
    image_path = directory / Path(image.get("name", "")).name
    if not image_path.is_file():
        raise FileNotFoundError(f"image {image_path.name} is missing next to annotations.xml")
    boxes = [
        (box.get("label", ""), [float(box.get(key, "0")) for key in ("xtl", "ytl", "xbr", "ybr")])
        for box in image.iter("box")
    ]
    unknown = {label for label, _ in boxes} - set(labels)
    if unknown:
        raise ValueError(f"boxes use labels missing from the label list: {sorted(unknown)}")
    return labels, image_path, boxes


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a CVAT task from this ALCE package.")
    parser.add_argument("--host", default="http://localhost:8080", help="your CVAT address")
    parser.add_argument("--user", required=True, help="your CVAT user name")
    parser.add_argument("--task-name", default=None, help="default: ALCE <image name>")
    options = parser.parse_args(arguments)

    labels, image_path, boxes = read_package(PACKAGE_DIRECTORY)
    try:
        from cvat_sdk import make_client
        from cvat_sdk.api_client import models
        from cvat_sdk.core.proxies.tasks import ResourceType
    except ImportError:
        print("Install the CVAT SDK first: pip install cvat-sdk", file=sys.stderr)
        return 1

    password = getpass.getpass(f"CVAT password for {options.user} at {options.host}: ")
    with make_client(options.host, credentials=(options.user, password)) as client:
        task = client.tasks.create_from_data(
            spec=models.TaskWriteRequest(
                name=options.task_name or f"ALCE {image_path.stem}",
                labels=[models.PatchedLabelRequest(name=name, type="rectangle") for name in labels],
            ),
            resource_type=ResourceType.LOCAL,
            resources=[str(image_path)],
        )
        label_ids = {label.name: label.id for label in task.get_labels()}
        shapes = [
            models.LabeledShapeRequest(
                type="rectangle", frame=0, label_id=label_ids[label], points=points
            )
            for label, points in boxes
        ]
        if shapes:
            task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
        print(f"Created task {task.id} with {len(shapes)} boxes:")
        print(f"{options.host.rstrip('/')}/tasks/{task.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
