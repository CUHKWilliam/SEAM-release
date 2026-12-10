"""Native MuJoCo / RoboSuite UR5e verification runner for SEAM tabletop tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Avoid Numba/LLVM incompatibilities on cloud hosts when RoboSuite imports transforms.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import numpy as np
from scipy.spatial.transform import Rotation

from seam.solver import build_gripper_frame_solver

WIDTH, HEIGHT = 640, 480
CAMERA = "agentview"
TABLE = 0.8
DOWN = Rotation.from_euler("x", np.pi)


def make_vessel(path: Path, radius: float, height: float, color: str, handle: bool = False) -> Path:
    """Build a hollow cylindrical vessel from collision boxes and a floor."""
    wall = []
    thickness = 0.004
    for angle in np.arange(16) * 2 * np.pi / 16:
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        wall.append(
            f'<geom group="0" rgba="{color}" density="400" friction="1.4 .02 .002" '
            f'name="rim{len(wall)}" type="box" pos="{x} {y} 0" '
            f'euler="0 0 {angle}" size="{thickness} {radius * 0.205} {height}" />'
        )
    wall.append(
        f'<geom group="0" rgba="{color}" density="400" friction="1.4 .02 .002" '
        f'name="base" type="cylinder" pos="0 0 {-height}" size="{radius} {thickness}" />'
    )
    if handle:
        wall.extend([
            f'<geom group="0" rgba="{color}" density="400" friction="1.4 .02 .002" '
            f'name="handle" type="box" pos="{-radius - 0.020} 0 0" size=".022 .011 .012"/>',
            f'<geom group="0" rgba="{color}" density="400" friction="1.4 .02 .002" '
            f'name="spout" type="box" pos="{radius + 0.010} 0 {height - 0.012}" size=".013 .015 .006"/>',
        ])
    path.write_text(
        f'''<mujoco model="vessel">
    <compiler angle="radian"/>
    <default><geom rgba="{color}" density="400" friction="1.4 0.02 0.002"/></default>
    <worldbody><body><body name="object">{"".join(wall)}</body>
    <site name="bottom_site" pos="0 0 {-height - thickness}" size=".001"/>
    <site name="top_site" pos="0 0 {height}" size=".001"/>
    <site name="horizontal_radius_site" pos="{radius + 0.035} {radius + 0.005} 0" size=".001"/>
    </body></worldbody></mujoco>'''
    )
    return path


def make_lid(path: Path) -> Path:
    """Build a pot lid with a graspable top knob."""
    path.write_text(
        '''<mujoco model="lid"><worldbody><body><body name="object">
    <geom group="0" name="disk" type="cylinder" size=".051 .005" rgba=".11 .27 .34 1" density="240"/>
    <geom group="0" name="knob" type="box" pos="0 0 .019" size=".014 .015 .012"
          rgba=".19 .24 .24 1" friction="2 .04 .004"/>
    </body><site name="bottom_site" pos="0 0 -.005" size=".001"/>
    <site name="top_site" pos="0 0 .031" size=".001"/>
    <site name="horizontal_radius_site" pos=".051 .051 0" size=".001"/>
    </body></worldbody></mujoco>'''
    )
    return path


def make_basket(path: Path) -> Path:
    """Build a self-contained open-top basket when external Sketchfab assets are not supplied."""
    return make_vessel(path, radius=0.075, height=0.036, color=".68 .52 .34 1", handle=False)


def _create_env(task: str, output: Path, assets: Path | None, record_video: bool):
    from robosuite.controllers import load_composite_controller_config
    from robosuite.environments.manipulation.lift import Lift
    from robosuite.environments.robot_env import RobotEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.objects import BallObject, BoxObject, MujocoXMLObject
    from robosuite.models.tasks import ManipulationTask
    from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

    class SeamTable(Lift):
        """RoboSuite Lift tabletop arena configured with SEAM task props."""

        def __init__(self):
            self.scenario = task
            self.output = output
            self.assets = assets
            controller = load_composite_controller_config(robot="UR5e")
            arm = controller["body_parts"]["right"]
            arm.update(input_type="absolute", input_ref_frame="world")
            super().__init__(
                robots="UR5e",
                controller_configs=controller,
                initialization_noise=None,
                has_renderer=False,
                has_offscreen_renderer=record_video,
                use_camera_obs=False,
                use_object_obs=False,
                control_freq=20,
                camera_names=CAMERA,
                horizon=1200,
                ignore_done=True,
                hard_reset=False,
                seed=7,
            )

        def _load_model(self):
            RobotEnv._load_model(self)
            robot = self.robots[0].robot_model
            robot.set_base_xpos(robot.base_xpos_offset["table"](self.table_full_size[0]))
            arena = TableArena(
                table_full_size=self.table_full_size,
                table_friction=self.table_friction,
                table_offset=self.table_offset,
            )
            arena.set_origin([0, 0, 0])
            self.placement_initializer = SequentialCompositeSampler(name="SEAM scene")

            def place(obj, x, y, elevation=0.0, collide=True):
                self.placement_initializer.append_sampler(
                    UniformRandomSampler(
                        name=obj.name,
                        mujoco_objects=obj,
                        x_range=[x, x],
                        y_range=[y, y],
                        rotation=0.0,
                        ensure_object_boundary_in_range=False,
                        ensure_valid_placement=collide,
                        reference_pos=self.table_offset,
                        z_offset=elevation,
                        rng=self.rng,
                    )
                )
                return obj

            self.beads = []
            if self.scenario == "basket":
                self.cube = place(
                    BoxObject(name="pickup", size=[0.023, 0.023, 0.024], rgba=[0.87, 0.28, 0.19, 1]),
                    -0.14,
                    -0.10,
                )
                mesh = (
                    self.assets / "sketchfab/basket/basket_0/model.xml"
                    if self.assets is not None
                    else None
                )
                if mesh is not None and mesh.is_file():
                    self.destination = place(MujocoXMLObject(str(mesh), name="basket", scale=0.58), 0.12, 0.12)
                else:
                    basket_xml = make_basket(self.output / "basket.xml")
                    self.destination = place(MujocoXMLObject(str(basket_xml), name="basket"), 0.12, 0.12)
            elif self.scenario == "lid":
                self.cube = place(MujocoXMLObject(str(make_lid(self.output / "lid.xml")), name="lid"), -0.14, -0.10)
                vessel = make_vessel(self.output / "pot.xml", 0.047, 0.033, ".24 .53 .62 1", True)
                self.destination = place(MujocoXMLObject(str(vessel), name="pot"), 0.13, 0.105)
            else:
                vessel = make_vessel(self.output / "cup.xml", 0.033, 0.044, ".24 .58 .71 1", True)
                bowl = make_vessel(self.output / "bowl.xml", 0.095, 0.026, ".85 .66 .31 1")
                self.cube = place(MujocoXMLObject(str(vessel), name="cup"), -0.12, -0.10)
                self.destination = place(MujocoXMLObject(str(bowl), name="bowl"), 0.11, 0.10)
                for i in range(9):
                    bead = BallObject(
                        name=f"bead{i}",
                        size=[0.0065],
                        rgba=[0.16, 0.60, 0.95, 1],
                        density=350,
                        friction=[0.26, 0.008, 0.001],
                    )
                    dx, dy = (i % 3 - 1) * 0.014, (i // 3 - 1) * 0.014
                    self.beads.append(place(bead, -0.12 + dx, -0.10 + dy, 0.021, False))

            self.model = ManipulationTask(
                mujoco_arena=arena,
                mujoco_robots=[r.robot_model for r in self.robots],
                mujoco_objects=[self.cube, self.destination, *self.beads],
            )

        def cost(self):
            return 0.0

        def reward(self, action=None):
            return 0.0

        def _check_success(self):
            return False

    return SeamTable()


class RolloutRecorder:
    """Execute SEAM-solved stages on the UR5e and record measured traces and optional RGB video."""

    def __init__(self, env, solver, output: Path, *, record_video: bool = True):
        self.env = env
        self.solve = solver
        self.output = output
        self.record_video = record_video
        self.sim = env.sim
        self.robot = env.robots[0]
        self.frame = 0
        self.stages = []
        self.frames = []
        prefix = self.robot.robot_model.naming_prefix
        self.links = [
            self.sim.model.body_name2id(prefix + name)
            for name in (
                "base",
                "shoulder_link",
                "upper_arm_link",
                "forearm_link",
                "wrist_1_link",
                "wrist_2_link",
                "wrist_3_link",
                "right_hand",
            )
        ]
        self.command = -1.0
        self.capture_frame()
        self.output.mkdir(exist_ok=True, parents=True)
        self.video = None
        if self.record_video:
            self.video = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "warning",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{WIDTH}x{HEIGHT}",
                    "-r",
                    "20",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output / "rgb.mp4"),
                ],
                stdin=subprocess.PIPE,
            )

    def pose(self) -> np.ndarray:
        idx = self.robot.eef_site_id["right"]
        return np.r_[
            self.sim.data.site_xpos[idx],
            Rotation.from_matrix(self.sim.data.site_xmat[idx].reshape(3, 3)).as_quat(),
        ]

    def body(self, obj):
        idx = self.sim.model.body_name2id(obj.root_body)
        return self.sim.data.body_xpos[idx].copy(), Rotation.from_quat(np.roll(self.sim.data.body_xquat[idx], -1))

    def frame_rgb(self) -> np.ndarray:
        rgb = self.sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA)[::-1]
        return np.ascontiguousarray(rgb)

    def observe(self, moving, target, kind: str) -> list[int]:
        if not self.record_video:
            return [0, 0]
        import cv2

        rgb = self.frame_rgb()
        seg = self.sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA, segmentation=True)[::-1]

        def part_geoms(obj, suffix):
            geoms = tuple(obj.visual_geoms)
            matching = tuple(name for name in geoms if suffix and suffix in name)
            return matching or geoms

        scenario = self.env.scenario
        moving_part = {"lid": "knob", "pour": "rim"}.get(scenario)
        target_part = "rim" if scenario in {"lid", "pour"} else None
        names = (part_geoms(moving, moving_part), part_geoms(target, target_part))
        colors = [(31, 188, 109), (70, 151, 249)]
        overlay = rgb.copy()
        pixels = []
        for geoms, color in zip(names, colors):
            ids = [self.sim.model.geom_name2id(name) for name in geoms]
            mask = (seg[..., 0] == 5) & np.isin(seg[..., 1], ids)
            overlay[mask] = np.round(overlay[mask] * 0.38 + np.asarray(color) * 0.62).astype(np.uint8)
            pixels.append(int(np.count_nonzero(mask)))
        cv2.imwrite(str(self.output / f"{kind}-mask.jpg"), overlay[..., ::-1])
        return pixels

    def capture_frame(self):
        def object_pose(obj):
            position, rotation = self.body(obj)
            return np.r_[position, rotation.as_quat()]

        self.frames.append({
            "links": self.sim.data.body_xpos[self.links].round(5).tolist(),
            "gripper": self.pose().round(5).tolist(),
            "object": object_pose(self.env.cube).round(5).tolist(),
            "receptacle": object_pose(self.env.destination).round(5).tolist(),
            "fingers": float(self.command),
            "particles": [self.body(bead)[0].round(5).tolist() for bead in self.env.beads],
        })

    def step_to(self, target: np.ndarray, steps: int):
        start = self.pose()
        r_start = Rotation.from_quat(start[3:])
        r_goal = Rotation.from_quat(target[3:])
        r_delta = r_start.inv() * r_goal
        rotvec_delta = r_delta.as_rotvec()
        ramp = min(20, max(1, steps // 2)) if np.linalg.norm(rotvec_delta) > 0.25 else 1
        for i in range(steps):
            alpha = min(1.0, (i + 1) / ramp)
            pos = (1.0 - alpha) * start[:3] + alpha * target[:3]
            rot = r_start * Rotation.from_rotvec(rotvec_delta * alpha)
            command = np.r_[pos, rot.as_rotvec(), self.command]
            self.env.step(command)
            if self.video is not None:
                self.video.stdin.write(self.frame_rgb().tobytes())
            self.frame += 1
            self.capture_frame()

    def move(self, title, target_xyz, target_rotation, relation, *, gripper=None, tilt=None, hold: int = 26):
        key = f"stage-{len(self.stages) + 1}"
        initial = self.pose()
        pixels = self.observe(self.env.cube, self.env.destination, key)
        source_name, source_xyz, target_name, anchor = relation
        predicted_source = np.asarray(target_xyz, dtype=np.float64)
        if source_name != "gripper":
            delta = target_rotation * Rotation.from_quat(initial[3:]).inv()
            predicted_source = predicted_source + delta.apply(source_xyz - initial[:3])
        offset = predicted_source - anchor
        semantic = {
            "move": dict(
                source=source_name,
                target=target_name,
                source_xyz=np.asarray(source_xyz).tolist(),
                target_xyz=np.asarray(anchor).tolist(),
                offset=offset.tolist(),
            )
        }
        literal = ", ".join(f"{v:.4f}" for v in offset)
        executed_program = (
            f"cost = move_cost(\n"
            f"    {source_name!r}, {target_name!r},\n"
            f"    relative_pos=[{literal}],\n"
            f")"
        )
        if tilt is not None:
            semantic["rotation"] = tilt
            executed_program += (
                f"\ncost += rotate_cost({source_name!r}, Vector({tilt['axis']!r}), "
                f"{tilt['angle_deg']})"
            )
        if gripper is not None:
            executed_program += "\n" + ("gripper_close_cost()" if gripper > 0 else "gripper_open_cost()")

        start_time = time.perf_counter()
        goal, costs = self.solve(initial, target_xyz, target_rotation, semantic)
        solve_time = time.perf_counter() - start_time
        start_frame = self.frame
        self.step_to(goal, hold)
        if gripper is not None:
            self.command = float(gripper)
            self.step_to(goal, 16)
        actual = self.pose()
        self.stages.append(
            dict(
                title=title,
                program=executed_program,
                start=start_frame / 20.0,
                end=self.frame / 20.0,
                solve_seconds=solve_time,
                goal=goal.tolist(),
                actual=actual.tolist(),
                cost=costs,
                input=dict(
                    current_pose=initial.tolist(),
                    target_xyz=np.asarray(target_xyz).tolist(),
                    target_quat=target_rotation.as_quat().tolist(),
                    semantic=semantic,
                ),
                mask=f"{key}-mask.jpg" if self.record_video else None,
                mask_pixels=pixels,
                tracking_error=float(np.linalg.norm(goal[:3] - actual[:3])),
            )
        )
        print(
            f"[{title}] cost={[round(c, 7) for c in costs]} "
            f"goal={goal[:3].round(4)} measured={actual[:3].round(4)}",
            flush=True,
        )
        return actual

    def close(self):
        if self.video is not None:
            self.video.stdin.close()
            if self.video.wait():
                raise RuntimeError("FFmpeg failed to encode the rollout video.")


def run_task(task: str, output: Path, *, assets: Path | None = None, record_video: bool = True) -> dict:
    """Execute one SEAM tabletop task in RoboSuite and return the metrics dictionary."""
    output.mkdir(exist_ok=True, parents=True)
    np.random.seed(7)
    env = _create_env(task, output, assets, record_video=record_video)
    env.reset()
    recorder = RolloutRecorder(env, build_gripper_frame_solver(), output, record_video=record_video)
    initial = recorder.pose()
    opening, _ = recorder.body(env.destination)
    source, source_rotation = recorder.body(env.cube)

    if task == "lid":
        pickup = source + np.array([0.0, 0.0, 0.021])
    elif task == "pour":
        pickup = source + source_rotation.apply(np.array([-0.061, 0.0, 0.0]))
    else:
        pickup = source

    part = {"lid": "lid knob", "basket": "object center", "pour": "cup handle"}[task]
    held_part = {"lid": "lid center", "basket": "object center", "pour": "cup center"}[task]
    destination = {"lid": "pot opening", "basket": "basket opening", "pour": "bowl center"}[task]

    def around(anchor_name, anchor, gripper=False):
        if not gripper:
            current, _ = recorder.body(env.cube)
            return held_part, current, anchor_name, np.asarray(anchor)
        return "gripper", recorder.pose()[:3], anchor_name, np.asarray(anchor)

    if record_video:
        import cv2

        cv2.imwrite(str(output / "initial.jpg"), recorder.frame_rgb()[..., ::-1])

    try:
        recorder.move("Approach the grasp point", pickup + [0, 0, 0.11], DOWN, around(part, pickup, gripper=True))
        grasp = recorder.move("Grasp the object", pickup, DOWN, around(part, pickup, gripper=True), gripper=1)
        raised = recorder.move(
            "Lift clear of the table", grasp[:3] + [0, 0, 0.16], DOWN, around("gripper at grasp", grasp[:3], gripper=True)
        )
        held, _ = recorder.body(env.cube)
        if held[2] - source[2] < 0.055:
            raise RuntimeError(f"Object did not lift with the gripper: dz={held[2] - source[2]:.3f}")

        local_object = DOWN.inv().apply(held - raised[:3])
        if task == "pour":
            center = opening + np.array([-0.032, 0.0, 0.185])
            aligned = recorder.move(
                "Align cup above bowl", center - DOWN.apply(local_object), DOWN, around(destination, opening), hold=40
            )
            actual_object, actual_rotation = recorder.body(env.cube)
            actual_wrist = Rotation.from_quat(aligned[3:])
            local_object = actual_wrist.inv().apply(actual_object - aligned[:3])
            object_in_gripper = actual_wrist.inv() * actual_rotation
            for title, angle, hold in (("Start tilting", 55, 35), ("Pour into the bowl", 95, 70)):
                desired = Rotation.from_euler("y", angle, degrees=True) * actual_rotation
                wrist = desired * object_in_gripper.inv()
                recorder.move(
                    title,
                    center - wrist.apply(local_object),
                    wrist,
                    around(destination, opening),
                    tilt=dict(
                        axis=[0, 1, 0],
                        angle_deg=angle,
                        base_quat=actual_rotation.as_quat().tolist(),
                        object_in_gripper=object_in_gripper.as_quat().tolist(),
                    ),
                    hold=hold,
                )
            opening, _ = recorder.body(env.destination)
            positions = np.asarray([recorder.body(bead)[0] for bead in env.beads])
            inside = np.linalg.norm(positions[:, :2] - opening[:2], axis=1) < 0.091
            inside &= np.abs(positions[:, 2] - opening[2]) < 0.04
            poured = int(np.count_nonzero(inside))
            success = poured >= 5
            evidence = {
                "particles_in_bowl": poured,
                "particle_count": len(env.beads),
                "particle_model": "rigid MuJoCo particles",
            }
        else:
            top = env.destination.top_offset[2]
            target = opening + np.array([0.0, 0.0, top + 0.10])
            above = recorder.move(
                "Align over the opening",
                target - DOWN.apply(local_object),
                DOWN,
                around(destination, opening + [0, 0, top]),
                hold=42,
            )
            desired_z = opening[2] + (top + 0.007 if task == "lid" else 0.03)
            held_after_alignment, _ = recorder.body(env.cube)
            wrist = Rotation.from_quat(above[3:])
            part_offset = DOWN.apply(wrist.inv().apply(held_after_alignment - above[:3]))
            release_xyz = np.r_[opening[:2], desired_z + (0.005 if task == "lid" else 0.045)] - part_offset
            recorder.move(
                "Place and release",
                release_xyz,
                DOWN,
                around(destination, opening + [0, 0, top]),
                gripper=-1,
            )
            recorder.move(
                "Retract",
                release_xyz + [0, 0, 0.13],
                DOWN,
                around("gripper at release", release_xyz, gripper=True),
            )
            opening, _ = recorder.body(env.destination)
            final, final_rotation = recorder.body(env.cube)
            xy_error = float(np.linalg.norm(final[:2] - opening[:2]))
            if task == "lid":
                height_error = float(abs(final[2] - desired_z))
                upright = float(final_rotation.as_matrix()[2, 2])
                success = xy_error < 0.024 and height_error < 0.022 and upright > 0.9
                evidence = {"xy_error_m": xy_error, "height_error_m": height_error, "upright": upright}
            else:
                success = xy_error < 0.06 and TABLE + 0.02 < final[2] < opening[2] + top + 0.03
                evidence = {"xy_error_m": xy_error, "object_height_m": float(final[2])}

        result = {
            "task": task,
            "success": bool(success),
            "evidence": evidence,
            "initial_pose": initial.tolist(),
            "simulator": "MuJoCo / RoboSuite UR5e",
            "frames": recorder.frame,
            "stages": recorder.stages,
        }
        output.joinpath("motion.json").write_text(
            json.dumps({"fps": 20, "frames": recorder.frames}, separators=(",", ":")) + "\n"
        )
        output.joinpath("run.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"RESULT {task} success={success} evidence={evidence}", flush=True)
        return result
    finally:
        recorder.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Run SEAM tabletop tasks in MuJoCo / RoboSuite.")
    parser.add_argument("task", choices=("lid", "basket", "pour", "all"))
    parser.add_argument("--output", type=Path, default=Path("reproduction/output/sim"))
    parser.add_argument("--assets", type=Path, default=None, help="Optional RoboCasa asset root for Sketchfab meshes.")
    parser.add_argument("--no-video", action="store_true", help="Skip offscreen RGB rendering and FFmpeg encoding.")
    args = parser.parse_args()

    tasks = ("lid", "basket", "pour") if args.task == "all" else (args.task,)
    summary = {}
    all_ok = True
    for task in tasks:
        res = run_task(task, args.output / task, assets=args.assets, record_video=not args.no_video)
        summary[task] = {"success": res["success"], "evidence": res["evidence"], "stages": len(res["stages"])}
        all_ok &= res["success"]
    print(json.dumps(summary, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
