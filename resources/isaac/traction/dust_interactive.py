"""Isaac viewport keyboard controls matching the MuJoCo Dust panel."""
import json
from time import time

def add_step(stage, depth=0.60):
    from pxr import Gf, UsdGeom, UsdPhysics

    step = UsdGeom.Cube.Define(stage, "/World/Step20cm")
    step.CreateSizeAttr(1.0)
    step.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.35, 0.12)])
    step.AddTranslateOp().Set(Gf.Vec3d(1.5 + depth / 2, .137, .1))
    step.AddScaleOp().Set(Gf.Vec3f(depth, 1.10, .20))
    UsdPhysics.CollisionAPI.Apply(step.GetPrim())


class InteractiveDriver:
    def __init__(self, app, log_path):
        import carb.input
        import omni.appwindow
        import omni.ui as ui

        self.app = app
        self.log = log_path.open("x", buffering=1)
        self.episode = 0
        self.episode_tick = 0
        self.enabled = False
        self.paused = True
        self.reset_requested = False
        self.held = set()
        self.leg = None
        self.jump = False
        self.state = 0
        self.key = carb.input.KeyboardInput
        self.event_type = carb.input.KeyboardEventType
        self.interface = carb.input.acquire_input_interface()
        self.keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self.subscription = self.interface.subscribe_to_keyboard_events(self.keyboard, self.on_keyboard)
        self.window = ui.Window("Dust simulation", width=375, height=135)
        with self.window.frame:
            with ui.VStack():
                self.status = ui.Label("")
                ui.Label("R: motors | Space: pause/resume | Backspace: reset")
                ui.Label("Arrows: drive/steer | Hold A/D: fast spin")
                ui.Label("K/L: shortest/longest legs | J: jump")
        self.show_state(0)

    def setup_scene(self, stage, step_depth=0.60):
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import UsdLux

        add_step(stage, step_depth)
        UsdLux.DomeLight.Define(stage, "/World/KeyLight").CreateIntensityAttr(1200.)
        set_camera_view(eye=[2.3, -3.0, 1.5], target=[.75, .14, .15])

    def on_keyboard(self, event):
        k = self.key
        key = event.input
        if key not in (k.UP, k.DOWN, k.LEFT, k.RIGHT, k.A, k.D, k.R, k.K, k.L, k.J, k.SPACE, k.BACKSPACE):
            return True
        if event.type in (self.event_type.KEY_PRESS, self.event_type.KEY_RELEASE):
            self.record("key", key=str(key).rsplit(".", 1)[-1],
                        pressed=event.type == self.event_type.KEY_PRESS)
        if event.type == self.event_type.KEY_PRESS:
            self.held.add(key)
            if key == k.R:
                self.enabled = not self.enabled
            elif key == k.SPACE:
                self.paused = not self.paused
            elif key == k.BACKSPACE:
                self.enabled = False
                self.paused = self.reset_requested = True
                self.held.clear()
                self.leg = None
                self.jump = False
            elif key in (k.K, k.L):
                self.leg = -1. if key == k.K else 1.
            elif key == k.J:
                self.jump = True
            self.show_state(self.state)
        elif event.type == self.event_type.KEY_RELEASE:
            self.held.discard(key)
        return False

    def record(self, kind, **values):
        self.log.write(json.dumps({
            "kind": kind, "wall_time": time(), "episode": self.episode,
            "tick": self.episode_tick, "t_s": self.episode_tick / 1000, **values,
        }, allow_nan=False) + "\n")

    def reset_log_episode(self):
        self.episode += 1
        self.episode_tick = 0
        self.record("reset")

    def packet(self, feedback):
        k = self.key
        request = dict(
            feedback=feedback, enabled=self.enabled,
            forward=int(k.UP in self.held) - int(k.DOWN in self.held),
            steer=int(k.RIGHT in self.held) - int(k.LEFT in self.held),
            spin=int(k.D in self.held) - int(k.A in self.held),
            leg=self.leg, jump=self.jump,
        )
        self.leg = None
        self.jump = False
        return request

    def show_state(self, state):
        if state != self.state:
            self.record("state_transition", from_state=self.state, to_state=state)
            print("DRIVER_STATE", state, flush=True)
        self.state = state
        name = {
            0: "Idle", 2: "Arming", 4: "Recovery", 5: "Balance",
            6: "Flight", 7: "Jump", 8: "ClimbStairs", 9: "ActionFault",
        }.get(state, f"State {state}")
        message = f"{name} | Motors {'ON' if self.enabled else 'OFF'} | {'PAUSED' if self.paused else 'RUNNING'}"
        if self.status.text != message:
            self.status.text = message
