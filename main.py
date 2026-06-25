import numpy as np
import moderngl
import moderngl_window as mglw
from moderngl_window import geometry
from spacecraft_model import SpacecraftModel

Q_INIT = np.array([0.0, 0.0, 1.0, 0.0])
W_INIT = np.array([0.02, 0.01, 0.015])

VERT = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;

in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;

out vec3 v_normal;
out vec3 v_world_pos;
out vec2 v_uv;

void main() {
    vec4 world  = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    v_normal    = normalize(u_normal_mat * in_normal);
    v_uv        = in_uv;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

FRAG = """
#version 330
uniform sampler2D u_hdri;
uniform vec3  u_sun_dir;
uniform vec3  u_sun_color;
uniform float u_sun_intensity;
uniform float u_ambient;
uniform float u_diffuse;
uniform float u_specular;
uniform float u_shininess;
uniform vec3  u_cam_pos;
uniform vec4  u_color;

in vec3 v_normal;
in vec3 v_world_pos;
in vec2 v_uv;
out vec4 f_color;

void main() {
    vec3 N    = normalize(v_normal);
    vec3 L    = normalize(u_sun_dir);
    vec3 V    = normalize(u_cam_pos - v_world_pos);
    vec3 H    = normalize(L + V);

    float diff     = max(dot(N, L), 0.0);
    float spec     = pow(max(dot(N, H), 0.0), u_shininess);
    float back_fill = max(dot(N, -L), 0.0) * 0.15;

    vec3 hdri_col  = texture(u_hdri, v_uv).rgb;
    vec3 ambient   = u_ambient  * (hdri_col + vec3(0.3));
    vec3 diffuse   = u_diffuse  * (diff + back_fill) * u_sun_color * u_sun_intensity;
    vec3 specular  = u_specular * spec * u_sun_color;

    vec3 result = (ambient + diffuse + specular) * u_color.rgb;
    result      = pow(result, vec3(1.0 / 2.2));
    f_color     = vec4(result, u_color.a);
}
"""

SKYBOX_VERT = """
#version 330
uniform mat4 u_vp;
in vec3 in_position;
out vec2 v_uv;

void main() {
    vec3 d  = normalize(in_position);
    float u = 0.5 + atan(d.x, -d.z) / 6.283185;
    float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) / 3.141593;
    v_uv        = vec2(u, v);
    vec4 pos    = u_vp * vec4(in_position * 0.999, 1.0);
    gl_Position = pos.xyww;
}
"""

SKYBOX_FRAG = """
#version 330
uniform sampler2D u_hdri;
in  vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 col = texture(u_hdri, v_uv).rgb;
    col      = clamp(col * 1.2, 0.0, 1.0);
    f_color  = vec4(col, 1.0);
}
"""


class StarshipViewer(mglw.WindowConfig):
    title        = "Project 80 – Starship ADCS Viewer"
    window_size  = (1280, 720)
    aspect_ratio = 1280 / 720
    resizable    = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # ── SPACECRAFT MODEL ──────────────────────────────────────────────
        self.model = SpacecraftModel(Q_INIT, W_INIT)

        # ── LIGHTING OVERRIDE (brighter) ──────────────────────────────────
        self.model.sun_direction     = np.array([1.0, 0.5, 0.8], dtype=np.float32)
        self.model.sun_direction    /= np.linalg.norm(self.model.sun_direction)
        self.model.sun_intensity     = 6.0
        self.model.ambient_strength  = 0.35
        self.model.diffuse_strength  = 1.0
        self.model.specular_strength = 0.6
        self.model.shininess         = 64.0

        # ── SHADER PROGRAMS ───────────────────────────────────────────────
        self.prog     = self.ctx.program(vertex_shader=VERT,       fragment_shader=FRAG)
        self.sky_prog = self.ctx.program(vertex_shader=SKYBOX_VERT, fragment_shader=SKYBOX_FRAG)

        # ── LOAD ASSETS ───────────────────────────────────────────────────
        self.model.load_assets(self.ctx)
        self.model.bind_mesh_vao(self.ctx, self.prog)

        self.model.angular_velocity = np.zeros(3)
        self.model.compute_lqr()
        self.model.angular_velocity = np.zeros(3)
        self.model.compute_lqr()
        self.model.angular_velocity = W_INIT.copy()
        self.model.attitude = Q_INIT.copy()  # ← aggiungi: ripristina anche attitude
        self.model.attitude /= np.linalg.norm(self.model.attitude)
        self.model._update_rotation_matrix()

        self.model.angular_velocity = W_INIT.copy()

        # ── SKYBOX ────────────────────────────────────────────────────────
        sky_mesh     = geometry.sphere(radius=500.0, sectors=64, rings=32)
        self.sky_vao = sky_mesh.instance(self.sky_prog)

        # ── CAMERA ────────────────────────────────────────────────────────────
        self.cam_distance = 3.0
        self.cam_yaw = 30.0
        self.cam_pitch = 10.0
        self._mouse_down = False

        # ── OPENGL STATE ──────────────────────────────────────────────────
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.front_face = "ccw"

    # ── CAMERA HELPERS ────────────────────────────────────────────────────

    def _look_at(self, eye, center, up):
        f = center - eye;       f /= np.linalg.norm(f)
        r = np.cross(f, up);    r /= np.linalg.norm(r)
        u = np.cross(r, f)
        M = np.eye(4, dtype=np.float32)
        M[0, :3] = r;  M[1, :3] = u;  M[2, :3] = -f
        T = np.eye(4, dtype=np.float32);  T[:3, 3] = -eye
        return M @ T

    def _perspective(self, fovy, aspect, near, far):
        f   = 1.0 / np.tan(np.deg2rad(fovy) / 2.0)
        M   = np.zeros((4, 4), dtype=np.float32)
        M[0, 0] = f / aspect
        M[1, 1] = f
        M[2, 2] = (far + near) / (near - far)
        M[2, 3] = (2 * far * near) / (near - far)
        M[3, 2] = -1.0
        return M

    def _camera_matrices(self):
        yaw = np.deg2rad(self.cam_yaw)
        pitch = np.deg2rad(self.cam_pitch)
        eye = self.cam_distance * np.array([
            np.cos(pitch) * np.sin(yaw),
            np.sin(pitch),
            np.cos(pitch) * np.cos(yaw),
        ], dtype=np.float32)
        target = np.zeros(3, dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        V = self._look_at(eye, target, up)
        P = self._perspective(45.0, self.aspect_ratio, 0.01, 5000.0)
        return P, V, eye

    # ── EVENTS ────────────────────────────────────────────────────────────

    def mouse_press_event(self, x, y, button):
        self._mouse_down = True

    def mouse_release_event(self, x, y, button):
        self._mouse_down = False

    def mouse_drag_event(self, x, y, dx, dy):
        if self._mouse_down:
            self.cam_yaw  += dx * 0.4
            self.cam_pitch = np.clip(self.cam_pitch - dy * 0.4, -89.0, 89.0)

    def mouse_scroll_event(self, x_offset, y_offset):
        self.cam_distance = float(np.clip(
            self.cam_distance - y_offset * 0.1, 0.1, 50.0
        ))

    # ── RENDER ────────────────────────────────────────────────────────────

    def on_render(self, time, frame_time):
        self.ctx.clear(0.01, 0.01, 0.02, 1.0)
        P, V, eye = self._camera_matrices()

        # SKYBOX
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        VP_sky = (P @ V).astype(np.float32)
        self.sky_prog["u_vp"].write(VP_sky.T.tobytes())
        self.sky_prog["u_hdri"].value = 0
        self.model.hdri_skybox.use(location=0)
        self.sky_vao.render()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        self.model.hdri_texture.use(location=1)
        self.prog["u_hdri"].value = 1

        # ── PHYSICS STEP ──────────────────────────────────────────────────
        self.model.update_dynamics()

        # ── MATRICES ──────────────────────────────────────────────────────
        M   = self.model.model_matrix.astype(np.float32)
        MVP = (P @ V @ M).astype(np.float32)
        N   = np.linalg.inv(M[:3, :3]).T.astype(np.float32)

        # ── MESH UNIFORMS ─────────────────────────────────────────────────
        self.prog["u_mvp"].write(MVP.T.tobytes())
        self.prog["u_model"].write(M.T.tobytes())
        self.prog["u_normal_mat"].write(N.T.tobytes())
        self.prog["u_hdri"].value          = 0
        self.prog["u_sun_dir"].write(self.model.sun_direction.tobytes())
        self.prog["u_sun_color"].write(self.model.sun_color.tobytes())
        self.prog["u_sun_intensity"].value = float(self.model.sun_intensity)
        self.prog["u_ambient"].value       = float(self.model.ambient_strength)
        self.prog["u_diffuse"].value       = float(self.model.diffuse_strength)
        self.prog["u_specular"].value      = float(self.model.specular_strength)
        self.prog["u_shininess"].value     = float(self.model.shininess)
        self.prog["u_cam_pos"].write(eye.tobytes())
        self.prog["u_color"].write(self.model.color_body.tobytes())
        self.model.hdri_texture.use(location=0)

        # ── DRAW ──────────────────────────────────────────────────────────
        self.model.vao.render(moderngl.TRIANGLES)


if __name__ == "__main__":
    mglw.run_window_config(StarshipViewer)