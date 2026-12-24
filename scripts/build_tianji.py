"""Extract the right M6/REVO3 and pedestal from the optimized TianjiRevo3 USD."""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics


OUTPUT = Path(__file__).resolve().parents[1] / "assets/tianji"


def build_usd(source: Path):
    model = source / "robot/optimized/usd/TianjiRevo3.usda"
    stage = Usd.Stage.Open(str(model))
    root = stage.GetDefaultPrim()
    assert root.GetCustomDataByKey("collisionProfile") == "optimized"
    for variant, selection in (("Physics", "physx"), ("Inspection", "mx_tips")):
        variants = root.GetVariantSet(variant)
        assert selection in variants.GetVariantNames()
        variants.SetVariantSelection(selection)

    # Flatten before removing specs so even the shared mesh library can stay upstream.
    stage = Usd.Stage.Open(stage.Flatten(addSourceFileComment=False))
    root = stage.GetDefaultPrim()
    root.SetCustomDataByKey("sampleLayout", "mx_tips")
    for group in root.GetChildren():
        for prim in group.GetChildren():
            name = prim.GetName()
            if name.startswith("left_") or name.endswith("_L") or name == "REVO3_Adapter_L_joint":
                stage.RemovePrim(prim.GetPath())

    # Group visual meshes under each rigid body for the task's ray caster.
    edits = Sdf.BatchNamespaceEdit()
    cache = UsdGeom.XformCache()
    for body in root.GetChild("Geometry").GetChildren():
        visuals = body.GetPath().AppendChild("visuals")
        stage.DefinePrim(visuals, "Xform")
        meshes = [p for p in Usd.PrimRange(body) if p.GetName().startswith("visual_")]
        for i, mesh in enumerate(meshes):
            relative, _ = cache.ComputeRelativeTransform(mesh, body)
            mesh.GetAttribute("xformOp:transform").Set(relative)
            edits.Add(mesh.GetPath(), visuals.AppendChild(f"visual_{i}"))
    if not stage.GetRootLayer().Apply(edits):
        raise RuntimeError("Could not group Tianji visual meshes")

    out = OUTPUT / "usd"
    out.mkdir(parents=True, exist_ok=True)
    tips = Counter()
    bodies = joints = colliders = 0
    for prim in stage.Traverse():
        name = prim.GetName()
        if name.startswith("mx_"):
            assert prim.GetAttribute("grasp:normal").Get() is not None
            assert not prim.HasAPI(UsdPhysics.CollisionAPI)
            tips[prim.GetParent().GetParent().GetName()] += 1
        bodies += prim.HasAPI(UsdPhysics.RigidBodyAPI)
        joints += prim.IsA(UsdPhysics.RevoluteJoint)
        colliders += prim.HasAPI(UsdPhysics.CollisionAPI)
        for rel in prim.GetRelationships():
            for target in rel.GetTargets():
                assert stage.GetPrimAtPath(target.GetPrimPath()), target
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and attr.HasAuthoredValue():
                file = Path(attr.Get().resolvedPath)
                shutil.copyfile(file, out / file.name)
                attr.Set(Sdf.AssetPath("./" + file.name))

    print(bodies, joints, colliders, tips)
    assert (joints, bodies, colliders) == (28, 33, 170)
    assert tips == {f"right_{digit}_DIP_link": 56 if digit == "thumb" else 21
                    for digit in ("thumb", "index", "middle", "ring", "little")}
    stage.GetRootLayer().Export(str(out / "TianjiRevo3Right.usdc"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source.resolve()
    build_usd(source)
