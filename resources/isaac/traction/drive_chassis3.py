"""Open the chassis3 driving scene with the shared wheel balance controller."""
from pathlib import Path

from isaacsim import SimulationApp


class DriverCommand:
    speed = 0.0
    heading = 0.0

    def speed_reference(self, _time):
        return self.speed


def run(app):
    import carb
    import carb.input
    import numpy as np
    import omni.appwindow
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdLux, UsdPhysics, UsdShade
    from xml.etree import ElementTree
    from chassis3_balance import WheelBalance
    from chassis3_traction import DT, SPAWN

    root = Path(__file__).resolve().parents[2]
    world = World(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1)
    prim = add_reference_to_stage(str(root / "isaac/chassis3_candidate.usd"), "/World/Robot")
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(0, 0, SPAWN))
    stage = omni.usd.get_context().get_stage()
    PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 30.0, Gf.Vec3f(0), Gf.Vec3f(0.45))
    step = UsdGeom.Cube.Define(stage, "/World/Step20cm")
    step.CreateSizeAttr(1.0)
    step.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.35, 0.12)])
    step.AddTranslateOp().Set(Gf.Vec3d(1.8, -.137, .1))
    step.AddScaleOp().Set(Gf.Vec3f(.6, 1.1, .2))
    UsdPhysics.CollisionAPI.Apply(step.GetPrim())
    for path, friction in (("/World/Ground/collisionPlane", 1.0), ("/World/Step20cm", 1.2)):
        material = UsdShade.Material.Define(stage, path + "Material")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction)
        physics.CreateDynamicFrictionAttr(friction)
        physics.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material, materialPurpose="physics")
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1200.0)

    base, = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    robot = world.scene.add(Articulation(str(base.GetPath()), name="chassis3"))
    motors = ElementTree.parse(root / "chassis3_robot.xml").findall("./actuator/motor")
    command = DriverCommand()
    pressed = set()
    reset_requested = False
    key = carb.input.KeyboardInput
    event_type = carb.input.KeyboardEventType

    def keyboard_event(event):
        nonlocal reset_requested
        if event.input not in (key.UP, key.DOWN, key.LEFT, key.RIGHT, key.SPACE, key.R):
            return True
        if event.type == event_type.KEY_PRESS:
            pressed.add(event.input)
            reset_requested |= event.input == key.R
        if event.type == event_type.KEY_RELEASE:
            pressed.discard(event.input)
        return False

    interface = carb.input.acquire_input_interface()
    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    subscription = interface.subscribe_to_keyboard_events(keyboard, keyboard_event)
    try:
        reset_requested = True
        frame = 0
        while app.is_running():
            if reset_requested:
                world.reset()
                robot.set_world_poses(np.array([[0, 0, SPAWN]], np.float32), np.array([[1, 0, 0, 0]], np.float32))
                robot.set_velocities(np.zeros((1, 6), np.float32))
                robot.set_joint_positions(np.zeros((1, len(robot.dof_names)), np.float32))
                robot.set_joint_velocities(np.zeros((1, len(robot.dof_names)), np.float32))
                indices = np.array([robot.get_dof_index(m.get("joint")) for m in motors])
                wheels = [robot.body_names.index(side + "_wheel") for side in ("left", "right")]
                command.speed = command.heading = 0.0
                controller = WheelBalance(command)
                tick = 0
                reset_requested = False
                set_camera_view(eye=[1.5, -2.5, 1.15], target=[0.4, -.14, .16])
                print("READY: arrows drive, Space brakes, R resets", flush=True)

            for _ in range(8):
                pos, quat = robot.get_world_poses()
                if not world.is_playing():
                    break
                target = 0.25 * ((key.UP in pressed) - (key.DOWN in pressed))
                if key.SPACE in pressed:
                    target = 0.0
                if tick < 400:
                    target = 0.0
                command.speed += float(np.clip(target - command.speed, -0.35 * DT, 0.35 * DT))
                command.heading += 0.50 * DT * ((key.LEFT in pressed) - (key.RIGHT in pressed))
                q = robot.get_joint_positions()[0, indices]
                dq = robot.get_joint_velocities()[0, indices]
                angular = robot.get_velocities()[0, 3:]
                links = robot._physics_view.get_link_transforms()[0]
                effort, _ = controller(tick, q[:4], dq[:4], quat[0], angular, float(links[wheels, 0].mean()))
                robot.set_joint_efforts(effort[None].astype(np.float32), joint_indices=indices)
                world.step(render=False)
                tick += 1
            if frame % 5 == 0 and world.is_playing():
                x, y = pos[0, :2]
                set_camera_view(eye=[x + 1.5, y - 2.5, 1.15], target=[x + .4, y - .14, .16])
            world.render()
            frame += 1
    finally:
        interface.unsubscribe_to_keyboard_events(keyboard, subscription)


if __name__ == "__main__":
    app = SimulationApp({"headless": False, "width": 1440, "height": 900})
    try:
        run(app)
    finally:
        app.close()
