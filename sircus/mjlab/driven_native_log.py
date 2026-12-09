"""Read-only native contact guard for actuator-driven approach motion.

Imported only when a native run starts. It does not change collision models,
solver options, contacts, joint state, or actuation.
"""
import warp as wp


@wp.kernel
def accumulate_approach_contacts(
    count: wp.array(dtype=wp.int32),
    worlds: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    distance: wp.array(dtype=wp.float32),
    moving: wp.array(dtype=wp.int32),
    ball_geom: int,
    grasp_allowed: wp.array(dtype=wp.int32),
    minimum: wp.array(dtype=wp.float32),
    pair: wp.array2d(dtype=wp.int32),
):
    world = wp.tid()
    closest = minimum[world]
    first = pair[world, 0]
    second = pair[world, 1]
    for contact in range(count[0]):
        if worlds[contact] == world:
            a = geom[contact][0]
            b = geom[contact][1]
            check = moving[a] != 0 or moving[b] != 0
            # The prescribed grasp permits only the ball/tool contact. A carried
            # ball touching the board, table, other arm or bucket is not ignored.
            if a == ball_geom:
                check = grasp_allowed[b] == 0
            elif b == ball_geom:
                check = grasp_allowed[a] == 0
            if check and distance[contact] < closest:
                closest = distance[contact]
                first = a
                second = b
    minimum[world] = closest
    pair[world, 0] = first
    pair[world, 1] = second


class ApproachContacts:
    def __init__(self, env):
        import mujoco
        import numpy as np
        import torch

        self.env = env
        moving = np.zeros(env.m.ngeom, dtype=np.int32)
        grasp = moving.copy()
        for index in range(env.m.ngeom):
            name = mujoco.mj_id2name(env.m, mujoco.mjtObj.mjOBJ_GEOM, index) or ""
            # Fixed bases are mounting geometry, not a moving link. All moving
            # links, the held board and the complete tool participate.
            moving[index] = int(name.startswith(("Arm10/", "Arm14/"))
                                and not any(part in name for part in ("/base_link/", "/link_base/")))
            grasp[index] = int(name.startswith("Arm10/") and any(
                part in name.lower() for part in ("/link6/", "finger", "gripper", "tool")))
        self.moving = wp.array(moving, dtype=wp.int32, device=env.sim.wp_device)
        self.grasp = wp.array(grasp, dtype=wp.int32, device=env.sim.wp_device)
        self.minimum = torch.full((env.n,), float("inf"), device=env.device)
        self.pair = torch.full((env.n, 2), -1, dtype=torch.int32, device=env.device)

    def step(self):
        sim = self.env.sim
        contact = sim.data.contact
        wp.launch(accumulate_approach_contacts, dim=self.env.n, inputs=[
            sim.data.nacon.wp_array, contact.worldid.wp_array, contact.geom.wp_array,
            contact.dist.wp_array, self.moving, self.env.native_geom_ids["ball"], self.grasp,
            wp.from_torch(self.minimum), wp.from_torch(self.pair),
        ], device=sim.wp_device)
