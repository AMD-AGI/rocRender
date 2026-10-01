#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Real application render loops for standard profilers, not a metric harness.

Use pinned application environments. MuJoCo --scene is a real exported kitchen
MJCF (assets resolved relative to its XML); Genesis uses its packaged Franka.
Warmup/frames are explicit caller choices. No per-frame timing or image metrics
are implemented here. RGB/depth/segmentation API passes and readbacks are part
of these GL workloads; native tensor throughput is a different output contract.
Multiple MuJoCo renderers use one EGL context per thread in this process.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("positive integer required")
    return value


def mujoco_loop(args):
    import mujoco
    barrier = Barrier(args.envs)

    def worker(index):
        # Context creation and ownership stay on the worker thread.
        model = mujoco.MjModel.from_xml_path(args.scene)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
            for frame in range(args.warmup + args.frames):
                barrier.wait()
                renderer.update_scene(data, camera=args.camera)
                renderer.render()
                renderer.enable_depth_rendering()
                renderer.render()
                renderer.disable_depth_rendering()
                if args.segmentation:
                    renderer.enable_segmentation_rendering()
                    renderer.render()
                    renderer.disable_segmentation_rendering()
    # Register each callback before another submission can fail. Abort before
    # executor shutdown waits: a missing worker can never satisfy Barrier(envs).
    def abort_on_error(future):
        if future.cancelled() or future.exception() is not None:
            barrier.abort()

    with ThreadPoolExecutor(max_workers=args.envs) as pool:
        futures = []
        try:
            for index in range(args.envs):
                future = pool.submit(worker, index)
                future.add_done_callback(abort_on_error)
                futures.append(future)
            for future in futures:
                future.result()
        except BaseException:
            barrier.abort()
            raise


def genesis_loop(args):
    import genesis as gs
    gs.init(backend=gs.cpu, logging_level="warning")
    # Each independent public Scene owns a Rasterizer/OffscreenRenderer and EGL
    # context. Keep build/render/destroy on this one owner thread: Genesis/Taichi
    # global state is not documented thread-safe. Contexts coexist, but this
    # serial application loop is not a claim of overlapping batch throughput.
    scenes, cameras = [], []
    try:
        for _ in range(args.envs):
            scene = gs.Scene(show_viewer=False, renderer=gs.renderers.Rasterizer())
            scenes.append(scene)  # Include partial construction in cleanup.
            scene.add_entity(gs.morphs.Plane())
            scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
            cameras.append(scene.add_camera(res=(args.width, args.height), pos=(2, 2, 1.5),
                                            lookat=(0, 0, 0.3), fov=45, GUI=False))
            scene.build()
        for frame in range(args.warmup + args.frames):
            for camera in cameras:
                camera.render(rgb=True, depth=True, segmentation=args.segmentation)
    finally:
        # Attempt every public cleanup even if an earlier scene fails to retire.
        from contextlib import ExitStack
        with ExitStack() as cleanup:
            for scene in scenes:
                cleanup.callback(scene.destroy)


def newton_loop(args):
    import warp as wp
    from newton import ModelBuilder
    from newton.viewer import ViewerGL
    wp.set_device("cpu")
    viewer = ViewerGL(width=args.width, height=args.height, headless=True,
                      num_frames=args.warmup + args.frames,
                      enable_cuda_interop=ViewerGL.CudaInterop(0))
    try:
        builder = ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.4, hy=0.4, hz=0.4)
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        viewer.set_model(model)
        for frame in range(args.warmup + args.frames):
            viewer.begin_frame(float(frame))
            viewer.log_state(model.state())
            viewer.end_frame()
            viewer.get_frame().numpy()  # Include the recording readback.
    finally:
        viewer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("application", choices=("mujoco", "genesis", "newton"))
    parser.add_argument("--scene", help="external kitchen MJCF and relative assets")
    parser.add_argument("--camera", default="-1", help="MuJoCo camera name or integer index")
    parser.add_argument("--width", type=positive, required=True)
    parser.add_argument("--height", type=positive, required=True)
    parser.add_argument("--envs", type=positive, default=1)
    parser.add_argument("--warmup", type=positive, required=True)
    parser.add_argument("--frames", type=positive, required=True)
    parser.add_argument("--segmentation", action="store_true")
    args = parser.parse_args()
    if args.application == "mujoco":
        if not args.scene:
            parser.error("MuJoCo requires --scene: no toy kitchen substitute")
        if args.camera.lstrip("-").isdigit():
            args.camera = int(args.camera)
    if args.application == "newton" and args.envs != 1:
        parser.error("ViewerGL recipe is one headless viewer")
    {"mujoco": mujoco_loop, "genesis": genesis_loop, "newton": newton_loop}[args.application](args)


if __name__ == "__main__":
    main()
