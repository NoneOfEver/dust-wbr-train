"""Export the dust-wbr-sim controlled Chassis3 as an Isaac import input."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET

def main(repo, output):
    sys.path.insert(0, str(repo))
    from chassis3 import _add_control_objects

    package = repo / "models/chassis3_sim_package"
    model = ET.parse(package / "chassis3_mujoco_scene.xml")
    _add_control_objects(model.getroot(), "wood")
    world = model.find("worldbody")
    for item in list(world):
        if item.tag != "body":
            world.remove(item)
    contact = model.find("contact")
    names = {}
    with (package / "geom_names.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            names[row["reference_scene_geom_name"]] = row["robot_geom_name"]
    for geom in world.iter("geom"):
        geom.set("name", names[geom.get("name")])
    for pair in contact.findall("pair"):
        if pair.get("geom2") in ("step_20cm", "floor"):
            contact.remove(pair)
        else:
            for key in ("geom1", "geom2"):
                pair.set(key, names[pair.get(key)])
    equality = model.find("equality")
    for entry in list(equality):
        if entry.get("name", "").startswith("startup_fixture_"):
            equality.remove(entry)
    for tag in ("keyframe", "sensor"):
        model.getroot().remove(model.find(tag))
    output.parent.mkdir(parents=True, exist_ok=True)
    meshes = output.parent / "meshes"
    if not meshes.exists():
        shutil.copytree(package / "meshes", meshes)
    model.write(output, encoding="utf-8", xml_declaration=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.repo.resolve(), args.output.resolve())
