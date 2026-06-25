import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import trimesh
import moderngl
from PIL import Image

# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────
_G_SCALE         = 1.0 / 1000.0

_R_BODY          = 4.5
_H_STARSHIP      = 50.0
_H_NOSE          = 10.0
_H_FLAP          = 12.0
_W_FLAP          = 2.5

_M_STARSHIP_DRY  = 100_000.0
_M_PROPELLANT    = 1_200_000.0
_M_STARSHIP_FULL = _M_STARSHIP_DRY + _M_PROPELLANT
_M_AVG           = (_M_STARSHIP_DRY + _M_STARSHIP_FULL) / 2.0

_MU_EARTH        = 3.986004418e14
_RE              = 6_371_000.0
_H_ORBIT         = 235_000.0


def _cylinder_inertia(m, r, h):
    ixx = (1.0 / 12.0) * m * (3 * r**2 + h**2)
    izz = 0.5 * m * r**2
    return np.diag([ixx, ixx, izz])


_I_STARSHIP = _cylinder_inertia(_M_AVG, _R_BODY, _H_STARSHIP)


class SpacecraftModel:
    """Starship upper stage physical and geometric model for 3-axis LQR stabilization (Project 80)."""

    def __init__(self, attitude, angular_velocity):
        self.attitude          = np.asarray(attitude, dtype=np.float64)
        self.angular_velocity  = np.asarray(angular_velocity, dtype=np.float64)
        self.attitude         /= np.linalg.norm(self.attitude)

        # ── MASS PROPERTIES ───────────────────────────────────────────────
        self.mass_dry        = _M_STARSHIP_DRY
        self.mass_propellant = _M_PROPELLANT
        self.mass_total      = _M_STARSHIP_FULL
        self.mass            = _M_AVG

        # ── INERTIA TENSOR ────────────────────────────────────────────────
        self.inertia_tensor     = _I_STARSHIP.copy()
        self.inertia_tensor_inv = np.linalg.inv(self.inertia_tensor)
        self.inertia_diag       = np.diag(self.inertia_tensor)

        # ── REAL GEOMETRY ─────────────────────────────────────────────────
        self.radius_real     = _R_BODY
        self.height_real     = _H_STARSHIP
        self.nose_height_real= _H_NOSE
        self.flap_height_real= _H_FLAP
        self.flap_width_real = _W_FLAP

        # ── SCALED GEOMETRY (1:1000) ──────────────────────────────────────
        self.geometry_scale  = _G_SCALE
        self.radius          = _R_BODY   * _G_SCALE
        self.height          = _H_STARSHIP * _G_SCALE
        self.nose_height     = _H_NOSE   * _G_SCALE
        self.flap_height     = _H_FLAP   * _G_SCALE
        self.flap_width      = _W_FLAP   * _G_SCALE
        self.center_of_mass  = np.array([0.0, 0.0, 0.40 * self.height], dtype=np.float64)
        self.s_bbox          = np.array([2*self.radius, 2*self.radius, self.height], dtype=np.float64)

        # ── RAPTOR ENGINES ────────────────────────────────────────────────
        self.num_engines_vac    = 3
        self.num_engines_sl     = 3
        self.thrust_raptor_vac  = 258_000.0
        self.thrust_raptor_sl   = 230_000.0
        self.thrust_total       = (self.num_engines_vac * self.thrust_raptor_vac +
                                   self.num_engines_sl  * self.thrust_raptor_sl)
        self.thrust_vector      = np.array([0.0, 0.0, self.thrust_total], dtype=np.float64)
        self.isp_vac            = 380.0
        self.isp_sl             = 330.0
        self.tvc_gimbal_max     = np.deg2rad(15.0)

        # ── REACTION WHEELS ───────────────────────────────────────────────────
        _beta = np.deg2rad(54.74)
        self.A_rw = np.array([
            [np.sin(_beta), 0.0, -np.sin(_beta), 0.0],
            [0.0, np.sin(_beta), 0.0, -np.sin(_beta)],
            [np.cos(_beta), np.cos(_beta), np.cos(_beta), np.cos(_beta)],
        ], dtype=np.float64)
        self.A_rw_pinv = np.linalg.pinv(self.A_rw)
        self.J_rw = np.diag([500.0, 500.0, 500.0, 500.0])  # era 0.012
        self.Omega_rw = np.zeros(4, dtype=np.float64)
        self.Omega_rw_max = 628.3
        self.tau_rw_max = np.full(4, 5e6, dtype=np.float64)  # era 0.1
        self.h_rw = self.A_rw @ self.J_rw @ self.Omega_rw

        # ── TORQUE ────────────────────────────────────────────────────────
        self.tau_cmd          = np.zeros(3, dtype=np.float64)
        self.tau_ext          = np.zeros(3, dtype=np.float64)
        self.tau_rw           = np.zeros(4, dtype=np.float64)

        # ── ORBITAL ENVIRONMENT ───────────────────────────────────────────
        self.mu_earth          = _MU_EARTH
        self.Re                = _RE
        self.orbit_altitude    = _H_ORBIT
        self.orbit_inclination = np.deg2rad(28.5)
        self.orbital_radius    = self.Re + self.orbit_altitude
        self.orbital_velocity  = np.sqrt(self.mu_earth / self.orbital_radius)
        self.orbital_rate      = self.orbital_velocity / self.orbital_radius
        self.nadir_inertial    = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.orbit_normal      = np.array([0.0, 1.0,  0.0], dtype=np.float64)

        # ── AERODYNAMIC SURFACES ──────────────────────────────────────────
        self.flap_count      = 4
        self.flap_area_each  = 12.0
        self.flap_area_total = np.full(4, self.flap_area_each, dtype=np.float64)
        self.flap_angles     = np.zeros(4, dtype=np.float64)
        self.flap_max_angle  = np.deg2rad(70.0)
        self.cd_nominal      = 0.4

        # ── ANGULAR MOMENTUM & ENERGY ─────────────────────────────────────
        self.angular_momentum = self.inertia_tensor @ self.angular_velocity
        self.kinetic_energy   = 0.5 * (self.angular_velocity @ self.angular_momentum)

        # ── BODY FRAME AXES & ROTATION ────────────────────────────────────
        self.body_x          = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.body_y          = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self.body_z          = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.rotation_matrix = np.eye(3, dtype=np.float64)
        self.model_matrix    = np.eye(4, dtype=np.float32)

        # ── SENSORS ───────────────────────────────────────────────────────
        self.gyro_noise_std       = 1.5e-4
        self.gyro_bias            = np.zeros(3, dtype=np.float64)
        self.gyro_bias_drift_std  = 8e-7
        self.star_tracker_noise_std = 2.4e-5
        self.sensor_measurement   = np.concatenate([self.attitude, self.angular_velocity])

        # ── QUEST ESTIMATION ──────────────────────────────────────────────────
        self.quest_num_stars = 4
        self.quest_weights = np.full(self.quest_num_stars, 1.0 / self.quest_num_stars, dtype=np.float64)
        self.quest_ref_vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.7071, 0.7071, 0.0],
        ], dtype=np.float64)
        self.quest_ref_vectors /= np.linalg.norm(self.quest_ref_vectors, axis=1, keepdims=True)
        self.quest_body_vectors = np.zeros((self.quest_num_stars, 3), dtype=np.float64)
        self.quest_B = np.zeros((3, 3), dtype=np.float64)
        self.quest_S = np.zeros((3, 3), dtype=np.float64)
        self.quest_sigma = 0.0
        self.quest_z = np.zeros(3, dtype=np.float64)
        self.quest_K = np.zeros((4, 4), dtype=np.float64)
        self.quest_lambda_max = 1.0
        self.quest_lambda_tol = 1e-10
        self.quest_max_iter = 50
        self.quest_q_est = self.attitude.copy()
        self.quest_residual = 0.0

        self.lqr_A = np.zeros((6, 6))
        self.lqr_B = np.zeros((6, 4))
        self.lqr_Q = np.diag([100.0, 100.0, 100.0, 1.0, 1.0, 1.0])
        self.lqr_R = np.diag([0.1, 0.1, 0.1, 0.1])
        self.lqr_P = np.zeros((6, 6))
        self.lqr_K = np.zeros((4, 6))

        # ── SIMULATION STATE ──────────────────────────────────────────────
        self.simulation_time          = 0.0
        self.dt                       = 0.05
        self.is_stabilized            = False
        self.stabilization_threshold  = 1e-3
        self.attitude_history         = []
        self.angular_velocity_history = []
        self.torque_history           = []
        self.time_history             = []
        self.kinetic_energy_history   = []

        # ── ASSET PATHS ───────────────────────────────────────────────────
        self.mesh_path      = "spacex_starship.glb"
        self.hdri_path      = "galaxy-night-landscape.jpg"

        # ── MESH OPTIONS ──────────────────────────────────────────────────
        self.mesh_scale        = np.array([_G_SCALE, _G_SCALE, _G_SCALE], dtype=np.float32)
        self.mesh_up_axis      = "Z"
        self.mesh_forward_axis = "Y"
        self.mesh_com_offset   = np.array([0.0, 0.0, self.center_of_mass[2]], dtype=np.float64)
        self.mesh_force_smooth = True
        self.mesh_vertices     = None
        self.mesh_normals      = None
        self.mesh_uvs          = None
        self.mesh_indices      = None

        # ── HDRI OPTIONS ──────────────────────────────────────────────────
        self.hdri_intensity     = 1.2
        self.hdri_rotation_deg  = 0.0
        self.hdri_use_as_skybox = True
        self.hdri_use_as_ibl    = True

        # ── LIGHTING ──────────────────────────────────────────────────────
        self.sun_direction      = np.array([1.0, 0.2, 0.5], dtype=np.float32)
        self.sun_direction     /= np.linalg.norm(self.sun_direction)
        self.sun_color          = np.array([1.0, 0.98, 0.95], dtype=np.float32)
        self.sun_intensity      = 3.5
        self.ambient_strength   = 0.05
        self.diffuse_strength   = 0.85
        self.specular_strength  = 0.90
        self.shininess          = 128.0
        self.bloom_threshold    = 0.85
        self.bloom_strength     = 0.40

        # ── RENDERING COLORS (RGBA) ───────────────────────────────────────
        self.color_body    = np.array([0.85, 0.85, 0.88, 1.0], dtype=np.float32)
        self.color_flap    = np.array([0.20, 0.20, 0.22, 1.0], dtype=np.float32)
        self.color_engine  = np.array([0.15, 0.15, 0.17, 1.0], dtype=np.float32)
        self.color_tile    = np.array([0.10, 0.10, 0.12, 1.0], dtype=np.float32)
        self.color_plume   = np.array([1.00, 0.55, 0.10, 0.85], dtype=np.float32)


    def tau_gravity_gradient(self):
        q0, q1, q2, q3 = self.attitude
        C = np.array([
            [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)],
        ])
        r_nadir_inertial = np.array([0.0, 0.0, -1.0])
        r_hat_body = C @ r_nadir_inertial
        coeff = 3.0 * self.mu_earth / self.orbital_radius ** 3
        return coeff * np.cross(r_hat_body, self.inertia_tensor @ r_hat_body)

    def dynamics(self, w):
        """Define dynamics equation."""
        orbital_tau = self.tau_gravity_gradient()
        dynamics = self.inertia_tensor_inv @ (
                np.cross(-w, (self.inertia_tensor @ w) + self.h_rw) + orbital_tau + self.tau_cmd
        )
        return dynamics

    def kinematics(self, q, w):
        """Define kinematics equation."""
        q0, q1, q2, q3 = q
        Xi = np.array([
            [-q1, -q2, -q3],
            [q0, -q3, q2],
            [q3, q0, -q1],
            [-q2, q1, q0],
        ], dtype=np.float64)
        return 0.5 * Xi @ w



    def update_dynamics(self):
        """Update dynamics equations using Rk4 integrator."""
        self.estimate()
        self.compute_control(np.array([1.0, 0.0, 0.0, 0.0]))


        q = self.attitude.copy()
        w = self.angular_velocity.copy()

        k1_q = self.kinematics(q, w)
        k1_w = self.dynamics(w)

        k2_q = self.kinematics(q + 0.5 * self.dt * k1_q, w + 0.5 * self.dt * k1_w)
        k2_w = self.dynamics(w + 0.5 * self.dt * k1_w)

        k3_q = self.kinematics(q + 0.5 * self.dt * k2_q, w + 0.5 * self.dt * k2_w)
        k3_w = self.dynamics(w + 0.5 * self.dt * k2_w)

        k4_q = self.kinematics(q + self.dt * k3_q, w + self.dt * k3_w)
        k4_w = self.dynamics(w + self.dt * k3_w)

        self.angular_velocity = w + (self.dt / 6) * (k1_w + 2 * k2_w + 2 * k3_w + k4_w)
        self.attitude = q + (self.dt / 6) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
        self.attitude /= np.linalg.norm(self.attitude)
        self._update_rotation_matrix()
        self._update_derived_quantities()
        self._log_state()
        self.simulation_time += self.dt


    # ------------------------------------------------------------------ #
    #  UTILITIES                                                           #
    # ------------------------------------------------------------------ #

    def _update_rotation_matrix(self):
        q0, q1, q2, q3 = self.attitude
        self.rotation_matrix = np.array([
            [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)],
        ], dtype=np.float64)
        self.body_x = self.rotation_matrix[:, 0]
        self.body_y = self.rotation_matrix[:, 1]
        self.body_z = self.rotation_matrix[:, 2]
        R = self.rotation_matrix.astype(np.float32)
        self.model_matrix = np.eye(4, dtype=np.float32)
        self.model_matrix[:3, :3] = R

    def _update_derived_quantities(self):
        w = self.angular_velocity
        self.angular_momentum = self.inertia_tensor @ w
        self.kinetic_energy = 0.5 * w @ self.angular_momentum
        if np.linalg.norm(w) < self.stabilization_threshold:
            self.is_stabilized = True

    def _log_state(self):
        self.attitude_history.append(self.attitude.copy())
        self.angular_velocity_history.append(self.angular_velocity.copy())
        self.torque_history.append(self.tau_cmd.copy())
        self.time_history.append(self.simulation_time)
        self.kinetic_energy_history.append(self.kinetic_energy)

    def load_mesh(self, path):
        mesh = trimesh.load(path, force="mesh")
        self.mesh_path = path
        self.mesh_vertices = mesh.vertices.astype(np.float32)
        self.mesh_normals = mesh.vertex_normals.astype(np.float32)
        self.mesh_uvs = (mesh.visual.uv.astype(np.float32)
                         if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None
                         else np.zeros((len(mesh.vertices), 2), dtype=np.float32))
        self.mesh_indices = mesh.faces.astype(np.uint32)

    # ── ASSET LOADING ─────────────────────────────────────────────────────────

    def load_assets(self, ctx: moderngl.Context) -> None:
        self._load_mesh(ctx)
        self._load_hdri(ctx)

    def _load_mesh(self, ctx: moderngl.Context) -> None:
        scene  = trimesh.load(self.mesh_path, force="scene")
        meshes = []
        for node_name in scene.graph.nodes_geometry:
            transform, geom_name = scene.graph[node_name]
            geom = scene.geometry[geom_name].copy()
            geom.apply_transform(transform)
            meshes.append(geom)
        combined = trimesh.util.concatenate(meshes)
        extents = combined.bounding_box.extents
        max_ext = float(extents.max())
        combined.apply_scale(1.0 / max_ext)
        combined.vertices -= combined.bounding_box.centroid
        if self.mesh_force_smooth:
            combined = trimesh.smoothing.filter_laplacian(combined, iterations=1)
        vertices = combined.vertices.astype("f4")
        normals  = combined.vertex_normals.astype("f4")
        indices  = combined.faces.astype("i4").flatten()
        if hasattr(combined.visual, "uv") and combined.visual.uv is not None:
            uvs = combined.visual.uv.astype("f4")
        else:
            nv      = vertices / (np.linalg.norm(vertices, axis=1, keepdims=True) + 1e-9)
            u_coord = 0.5 + np.arctan2(nv[:, 0], nv[:, 2]) / (2 * np.pi)
            v_coord = 0.5 - np.arcsin(np.clip(nv[:, 1], -1, 1)) / np.pi
            uvs     = np.stack([u_coord, v_coord], axis=1).astype("f4")
        self.mesh_vertices = ctx.buffer(vertices.tobytes())
        self.mesh_normals  = ctx.buffer(normals.tobytes())
        self.mesh_uvs      = ctx.buffer(uvs.tobytes())
        self.mesh_indices  = ctx.buffer(indices.tobytes())
        self.mesh_index_count = len(indices)

    def bind_mesh_vao(self, ctx: moderngl.Context, program: moderngl.Program) -> None:
        self.vao = ctx.vertex_array(
            program,
            [
                (self.mesh_vertices, "3f", "in_position"),
                (self.mesh_normals,  "3f", "in_normal"),
                (self.mesh_uvs,      "2f", "in_uv"),
            ],
            index_buffer=self.mesh_indices,
        )

    def _load_hdri(self, ctx: moderngl.Context) -> None:
        img = Image.open(self.hdri_path).convert("RGB")
        data = np.asarray(img, dtype="f4") / 255.0
        data = np.power(data, 2.2)
        data = (data * self.hdri_intensity).clip(0.0, 1.0)
        data = (data * 255.0).astype("u1")
        if self.hdri_rotation_deg != 0.0:
            shift = int(data.shape[1] * self.hdri_rotation_deg / 360.0)
            data = np.roll(data, shift, axis=1)
        w, h = img.width, img.height

        self.hdri_texture = ctx.texture((w, h), 3, data.tobytes())
        self.hdri_texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.hdri_texture.repeat_x = True
        self.hdri_texture.repeat_y = False
        self.hdri_texture.build_mipmaps()

        self.hdri_skybox = ctx.texture((w, h), 3, data.tobytes())
        self.hdri_skybox.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.hdri_skybox.repeat_x = True
        self.hdri_skybox.repeat_y = False
        self.hdri_skybox.build_mipmaps()

    def estimate(self):
        """Attitude estimation using QUEST method."""
        # 1 — simulate star tracker measurements
        self.quest_body_vectors = (self.rotation_matrix @ self.quest_ref_vectors.T).T + np.random.normal(0.0, self.star_tracker_noise_std, (self.quest_num_stars, 3))

        # 2 — normalize body vectors
        norms = np.linalg.norm(self.quest_body_vectors, axis=1, keepdims=True)
        self.quest_body_vectors /= np.where(norms > 1e-9, norms, 1.0)

        # 3 — build attitude profile matrix B
        self.quest_B = sum(self.quest_weights[i] * np.outer(self.quest_body_vectors[i], self.quest_ref_vectors[i]) for i in range(self.quest_num_stars))

        # 4 — extract S, sigma, z from B
        self.quest_S = self.quest_B + self.quest_B.T
        self.quest_sigma = np.trace(self.quest_B)
        self.quest_z = np.array([
            self.quest_B[1,2] - self.quest_B[2, 1],
            self.quest_B[2, 0] - self.quest_B[0, 2],
            self.quest_B[0, 1] - self.quest_B[1, 0],
        ])

        # 5 — build Davenport K matrix
        self.quest_K = np.zeros((4, 4), dtype=np.float64)
        self.quest_K[0, 0] = self.quest_sigma
        self.quest_K[0, 1:] = self.quest_z
        self.quest_K[1:, 0] = self.quest_z
        self.quest_K[1:, 1:] = self.quest_S - self.quest_sigma * np.eye(3)

        # 6 — Newton-Raphson to find lambda_max
        lam = 1.0
        for _ in range(self.quest_max_iter):
            a = lam ** 4
            b = -(np.trace(self.quest_K @ self.quest_K) / 2.0) * lam ** 2
            s2 = self.quest_sigma ** 2
            z2 = float(self.quest_z @ self.quest_z)
            S2 = self.quest_S @ self.quest_S
            c = (s2 * z2 +
                 np.trace(S2) / 2.0 -
                 (s2 ** 2 + z2) * lam ** 0) * lam
            eigvals = np.linalg.eigvalsh(self.quest_K)
            lam = float(eigvals.max())
            break
        self.quest_lambda_max = lam

        # 7 — reconstruct optimal quaternion
        A = (self.quest_lambda_max + self.quest_sigma) * np.eye(3) - self.quest_S
        alpha = np.linalg.solve(A, self.quest_z)
        q_vec = np.append(alpha, 1.0)
        q_vec /= np.linalg.norm(q_vec)

        # 8 — reorder to [q0, q1, q2, q3] and store
        self.quest_q_est = np.array([q_vec[3], q_vec[0], q_vec[1], q_vec[2]])
        if self.quest_q_est[0] < 0.0:
            self.quest_q_est = -self.quest_q_est

        # 9 — compute residual
        self.quest_residual = float(1.0 - self.quest_lambda_max)

        # 10 — update attitude and sensor measurement
        self.sensor_measurement = np.concatenate([self.quest_q_est, self.angular_velocity])

    def compute_lqr(self):
        """LQR optimal gain via linearization and Riccati equation."""
        # ── LINEARIZED STATE MATRIX A (6x6) ──────────────────────────────────
        w = self.angular_velocity
        Iw = self.inertia_tensor @ w
        W = np.array([
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ])
        IW = np.array([
            [0.0, -Iw[2], Iw[1]],
            [Iw[2], 0.0, -Iw[0]],
            [-Iw[1], Iw[0], 0.0],
        ])
        A_att = 0.5 * np.array([
            [0.0, w[2], -w[1]],
            [-w[2], 0.0, w[0]],
            [w[1], -w[0], 0.0],
        ])
        A_dyn = self.inertia_tensor_inv @ (-IW - W @ self.inertia_tensor)
        self.lqr_A = np.zeros((6, 6))
        self.lqr_A[:3, :3] = A_att
        self.lqr_A[:3, 3:] = 0.5 * np.eye(3)
        self.lqr_A[3:, 3:] = A_dyn

        # ── LINEARIZED INPUT MATRIX B (6x4) ──────────────────────────────────
        B_dyn = self.inertia_tensor_inv @ self.A_rw
        self.lqr_B = np.zeros((6, 4))
        self.lqr_B[3:, :] = B_dyn

        # ── LQR WEIGHTS ───────────────────────────────────────────────────────
        self.lqr_Q = np.diag([1e6, 1e6, 1e6, 1e4, 1e4, 1e4])
        self.lqr_R = np.diag([1e-8, 1e-8, 1e-8, 1e-8])

        # ── SOLVE CONTINUOUS ALGEBRAIC RICCATI EQUATION ───────────────────────
        self.lqr_P = sp.linalg.solve_continuous_are(self.lqr_A, self.lqr_B, self.lqr_Q, self.lqr_R)

        # ── COMPUTE OPTIMAL GAIN MATRIX K (4x6) ──────────────────────────────
        self.lqr_K = np.linalg.inv(self.lqr_R) @ self.lqr_B.T @ self.lqr_P

    def compute_control(self, q_ref):
        """Compute LQR control torque and distribute to reaction wheels."""
        # ── ATTITUDE ERROR QUATERNION ─────────────────────────────────────────
        q0, q1, q2, q3 = self.quest_q_est
        r0, r1, r2, r3 = q_ref
        dq0 = r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3
        dq1 = r0 * q1 - r1 * q0 + r2 * q3 - r3 * q2
        dq2 = r0 * q2 - r1 * q3 - r2 * q0 + r3 * q1
        dq3 = r0 * q3 + r1 * q2 - r2 * q1 - r3 * q0
        dq = np.array([dq0, dq1, dq2, dq3])
        if dq[0] < 0.0:
            dq = -dq

        # ── STATE ERROR VECTOR (6x1) ──────────────────────────────────────────
        delta_q_vec = dq[1:]
        delta_w = self.angular_velocity
        x_err = np.concatenate([delta_q_vec, delta_w])

        # ── LQR CONTROL LAW: tau_cmd = -K @ x_err ────────────────────────────
        self.tau_rw  = -self.lqr_K @ x_err
        self.tau_rw = np.clip(self.tau_rw, -self.tau_rw_max, self.tau_rw_max)

        # ── MAP RW TORQUES TO BODY TORQUE ─────────────────────────────────────
        self.tau_cmd = self.A_rw @ self.tau_rw

        # ── UPDATE REACTION WHEEL SPEEDS ──────────────────────────────────────
        self.Omega_rw += (self.tau_rw / np.diag(self.J_rw)) * self.dt
        self.Omega_rw = np.clip(self.Omega_rw, -self.Omega_rw_max, self.Omega_rw_max)
        self.h_rw = self.A_rw @ self.J_rw @ self.Omega_rw