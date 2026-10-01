#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Executable bounded B2/B5 native Lambert workload using standard trimesh assets.

Usage (inside the selected ROCm PyTorch/trimesh environment):
  bash run.sh live -- python3 native.py --asset /external/scene.glb --envs 1024 \
      --size 128 --frames 10 --library /installed/libgallium.so
  bash run.sh rocprof -- python3 native.py --asset /external/scene.glb --envs 1024 \
      --size 128 --model-step project_model:step --library /installed/libgallium.so
  python3 native.py --asset /external/scene.glb --envs 1024 --describe

model-step receives (color_uint8, depth_float32, segmentation_uint32) on the
explicit consumer stream, in [N*M,H,W,C], with bottom-up padded rows. It must
queue work on that current stream, not retain aliases beyond the call, and return
None. This workload deliberately uses the existing first Lambert/nearest/clamp
material contract, not a replacement GL renderer or full application/PBR parity.
Multi-material/per-face colors are rejected rather than silently approximated.
--describe is CPU-only: parses the same real asset and constructs N*M camera and
instance descriptors, without allocation/import, GPU rendering, or timing claims.
"""
import argparse
import ctypes as C
import hashlib
import importlib
import json
import pathlib
import sys

# Reuse the installed driver binding, including its VMM/DLPack epoch owner.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'python'))
from instinct_batch import Camera, Instance, Material, Scene


def load_asset(path):
    import numpy as np
    import trimesh
    scene = trimesh.load_scene(path, process=False)
    meshes, nodes = {}, []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError('only triangle mesh scene nodes are supported')
        if key not in meshes:
            visual = mesh.visual
            vertices = np.zeros((len(mesh.vertices), 12), dtype=np.float32)
            vertices[:, :3] = mesh.vertices
            vertices[:, 3:6] = mesh.vertex_normals
            vertices[:, 8:12] = 1
            texture, base = None, np.ones(4, dtype=np.float32)
            if visual.kind == 'texture':
                if visual.uv is None or len(visual.uv) != len(vertices):
                    raise ValueError('textured asset must provide per-vertex UVs')
                vertices[:, 6:8] = visual.uv
                material = visual.material
                if (isinstance(material, trimesh.visual.material.MultiMaterial) or
                        getattr(visual, 'face_materials', None) is not None):
                    raise ValueError('multi-material/per-face material assets are unsupported')
                image = getattr(material, 'baseColorTexture', None)
                if image is None:
                    image = getattr(material, 'image', None)
                if image is not None:
                    # PIL row0 is top; trimesh UV v0 is bottom. One row flip
                    # converts to native GL bottom-up texture storage.
                    texture = np.ascontiguousarray(np.asarray(image.convert('RGBA'))[::-1], dtype=np.uint8)
                    if max(texture.shape[:2]) > 4096:
                        raise ValueError('native texture dimension exceeds 4096')
                factor = getattr(material, 'baseColorFactor', None)
                if factor is None:
                    factor = getattr(material, 'diffuse', None)
                if factor is not None:
                    base = np.asarray(factor, dtype=np.float32) / 255
            elif visual.kind == 'face':
                raise ValueError('per-face colors require a split mesh and are unsupported')
            elif visual.kind == 'vertex':
                vertices[:, 8:12] = np.asarray(visual.vertex_colors, dtype=np.float32) / 255
            if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
                raise ValueError('native asset requires triangle faces')
            indices = np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.uint32)
            if (not len(vertices) or not len(indices) or not np.isfinite(vertices).all() or
                    not np.isfinite(base).all()):
                raise ValueError('asset must contain finite nonempty triangle meshes/materials')
            meshes[key] = (vertices, indices, texture, base)
        model = np.asarray(transform, dtype=np.float32)
        if not np.isfinite(model).all():
            raise ValueError('asset node transform must be finite')
        normal = np.eye(4, dtype=np.float32)
        normal[:3, :3] = np.linalg.inv(model[:3, :3]).T
        nodes.append((key, model, normal))
    if not nodes or scene.bounds is None:
        raise ValueError('asset has no renderable geometry')
    return scene, meshes, nodes


def descriptors(scene, meshes, nodes, envs, cameras):
    import numpy as np
    import trimesh
    count = len(nodes)
    if count >= 2**32 or envs * cameras >= 2**32:
        raise ValueError('native descriptor count exceeds uint32')
    # Mesh handles are shared; model/normal/material records are O(N*instances).
    storage, ids = [], []
    scenes = (Scene * envs)()
    for s in range(envs):
        instances = (Instance * count)()
        for j, (key, model, normal) in enumerate(nodes):
            base = meshes[key][3]
            material = Material((C.c_float * 4)(*base), (C.c_float * 3)(0, 0, 1), .25, .75, None)
            instances[j] = Instance(None, material, (C.c_float * 16)(*model.T.flat),
                                    (C.c_float * 16)(*normal.T.flat))
        storage.append(instances)
        ids.append(list(range(1, count + 1)))
        scenes[s] = Scene(instances, count)
    grid = (Camera * (envs * cameras))()
    extent = float(np.linalg.norm(scene.bounds[1] - scene.bounds[0]))
    near, far = max(extent * .001, 1e-4), max(extent * 20, 1)
    fov = 45.
    f = 1 / np.tan(np.radians(fov) / 2)
    projection = np.zeros((4, 4))
    projection[0, 0] = projection[1, 1] = f
    projection[2, 2] = -(far + near) / (far - near)
    projection[2, 3] = -2 * far * near / (far - near)
    projection[3, 2] = -1
    for s in range(envs):
        for c in range(cameras):
            angle = 2 * np.pi * (c / cameras + s / max(envs, 1) / cameras)
            rotation = trimesh.transformations.rotation_matrix(angle, [0, 1, 0])
            pose = trimesh.scene.cameras.look_at(scene.bounds, [fov, fov], rotation=rotation, pad=1.2)
            vp = np.asarray(projection @ np.linalg.inv(pose), dtype=np.float32)
            grid[s * cameras + c] = Camera((C.c_float * 16)(*vp.T.flat), (C.c_float * 4)(.05, .05, .05, 1))
    return scenes, storage, ids, grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset', type=pathlib.Path, required=True)
    p.add_argument('--envs', type=int, default=1)
    p.add_argument('--cameras', type=int, default=1)
    p.add_argument('--size', type=int, choices=(128, 256), default=128)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--library', type=pathlib.Path)
    p.add_argument('--model-step', help='existing Python module:function, executed on consumer stream')
    p.add_argument('--describe', action='store_true')
    a = p.parse_args()
    if not 0 < a.envs <= 4096 or not 0 < a.cameras <= 64 or a.frames < 1 or a.warmup < 0:
        p.error('envs=1..4096, cameras=1..64, frames>0 and warmup>=0 required')
    scene, meshes, nodes = load_asset(a.asset)
    scenes, storage, ids, cameras = descriptors(scene, meshes, nodes, a.envs, a.cameras)
    planes = a.envs * a.cameras
    row = (a.size * 4 + 63) // 64 * 64
    print(json.dumps({'asset': str(a.asset.resolve()), 'asset_sha256': hashlib.sha256(a.asset.read_bytes()).hexdigest(),
                      'envs': a.envs, 'cameras': a.cameras, 'unique_meshes': len(meshes),
                      'instances_per_env': len(nodes), 'triangles_unique': sum(len(m[1]) // 3 for m in meshes.values()),
                      'descriptor_bytes': C.sizeof(scenes) + C.sizeof(cameras) + sum(C.sizeof(s) for s in storage),
                      'output_bytes': 256 + planes * row * a.size * 3, 'contract': 'Lambert_RGBA8_window_depth_uint32_ID'}, sort_keys=True), flush=True)
    if a.describe:
        return
    if a.library is None:
        p.error('--library is required for GPU execution')
    from instinct_batch import Batch
    import torch
    torch.empty(0, device='cuda')  # Select/initialize ROCm before native screen.
    callback = None
    if a.model_step:
        module, name = a.model_step.rsplit(':', 1)
        callback = getattr(importlib.import_module(module), name)
    batch = Batch(a.library)
    handles, textures, output, tensors, fence = {}, {}, None, None, None
    stream = None
    try:
        stream = torch.cuda.Stream()
        for key, (vertices, indices, texture, base) in meshes.items():
            handles[key] = batch.mesh(vertices, indices)
            if texture is not None:
                textures[key] = batch.texture(texture)
        for instances in storage:
            for j, (key, model, normal) in enumerate(nodes):
                instances[j].mesh = handles[key].pointer
                instances[j].material.texture = textures[key].pointer if key in textures else None
        output = batch.render_output(planes, a.size, a.size)
        for frame in range(a.warmup + a.frames):
            fence = batch.render_grid(scenes, cameras, output, camera_count=a.cameras, instance_ids=ids)
            if callback:
                output.release(stream)
                with torch.cuda.stream(stream):
                    if tensors is None:
                        tensors = tuple(torch.from_dlpack(view) for view in (output.color, output.depth, output.segmentation))
                    # Persistent zero-copy aliases survive all frames; explicit
                    # acquire protects each next render from consumer work.
                    if callback(*tensors) is not None:
                        raise ValueError('model_step must return None and not retain output aliases')
                output.acquire(stream)
            if callback is None:
                fence.wait()
            fence.close()
            fence = None
        if callback is not None:
            # One terminal wait catches async consumer/render failures without
            # turning each steady-state model step into a CPU synchronization.
            stream.synchronize()
    finally:
        if fence is not None:
            fence.close()
        tensors = None
        if output is not None:
            output.close()
        for texture in textures.values():
            texture.close()
        for handle in handles.values():
            handle.close()
        batch.close()
    # Report success only after completion AND ownership cleanup succeeded.
    print(f'PASS native real-asset loop frames={a.frames} warmup={a.warmup} envs={a.envs} cameras={a.cameras} consumer={bool(callback)}', flush=True)


if __name__ == '__main__':
    main()
