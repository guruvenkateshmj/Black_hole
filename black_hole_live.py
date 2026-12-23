"""
Fly around a spinning black hole, live.

Install:  pip install moderngl glfw
Run:      python black_hole_live.py
Keep this file in the same folder as kerr_black_hole.py (it borrows the sky).

  drag mouse      move around the hole      up / down      change the spin
  scroll          closer / further          left / right   darker / brighter
  1  2  3         540p / 720p / 1080p while moving
  T star    D disk    G spacetime grid    P patches      (on / off)
  SPACE  pause    S  save picture    R  reset    ESC  quit

To see the star turn into a ring: press D, drag until the angle in the title
is about 90, wait until the star passes behind the hole, then press SPACE.

HOW IT WORKS: three small programs run on the graphics chip, one after another.
  TRACE  follows one light ray per pixel and notes where it ended up (slow)
  PAINT  turns "where it ended up" into a colour (fast)
  SHOW   stretches the finished picture over the window (very fast)
While you hold still, the rays don't change, so only PAINT has to run again.
A moving star changes what the rays hit, so then TRACE runs for every frame.
GRID draws the spacetime grid on top. That one is an illustration: it shows
the shape of space, not something you would really see.

Units: G = c = M = 1, like in kerr_black_hole.py.
"""

import time
from types import SimpleNamespace

import glfw
import matplotlib.pyplot as plt
import moderngl
import numpy as np

from kerr_black_hole import disk_inner_radius, horizon_radius, make_sky

# ---------------- SETTINGS: play with these ----------------
MOVING_SIZES = [(960, 540), (1280, 720), (1920, 1080)]   # keys 1, 2, 3
MOVING_STEP = 0.03          # bigger = faster but less accurate
STILL_SIZE = (3840, 2160)   # 1080p with 4 rays per pixel
STILL_STEP = 0.01
STRIPS = 24                 # the sharp picture is made in this many pieces
FIELD_OF_VIEW = 44.0        # degrees, left to right
DISK_OUTER = 16.0
DISK_TEMPERATURE = 3800.0   # hottest part of the disk, in kelvin
STAR_DISTANCE = 20.0        # keep it bigger than DISK_OUTER + STAR_SIZE
STAR_SIZE = 2.0
STAR_TEMPERATURE = 15000.0
STAR_BRIGHTNESS = 0.12      # turned down on purpose, to keep its colour
GRID_SIZE = 45.0            # how far out the grid reaches
GRID_DROP = 3.0             # how far below the disk its outer edge sits
GRID_DEPTH = 0.6            # 1 = true depth of the funnel, less = squashed
TIME_SPEED = 12.0           # black hole time units per second
MAX_FPS = 60
# -----------------------------------------------------------


# ---------------- THE THREE GRAPHICS PROGRAMS (GLSL) ----------------

# Draws one giant triangle that covers the whole picture
COVER_EVERYTHING = """
#version 330 core
void main() {
    vec2 corner = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                       (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
"""

TRACE = """
#version 330 core
uniform vec2 size;          // picture size in pixels
uniform float zoom;
uniform float a;            // spin
uniform float cam_r;
uniform float cam_theta;
uniform float disk_in;
uniform float disk_out;
uniform float u_max;        // 1 / horizon radius (just outside it)
uniform float step_size;
uniform int max_steps;
uniform float star_r;
uniform float star_size;    // 0 = no star
uniform float star_phi;     // where the star is now, seen from the camera

// What we note down for each ray:
//   hit the disk:  (r, phi, colour shift, light travel time)
//   hit the sky:   (-1, theta, phi, 0)
//   hit the star:  (-2, how directly we face its surface, colour shift, 0)
//   fell in:       (0, 0, 0, 0)
out vec4 result;

// We track two things:
//   u = 1 / distance from the hole
//   n = direction from the hole to the light, an arrow of length 1
// An arrow has no trouble at the poles, unlike the angles theta and phi.

float push_on_u(float u, float K, float w) {
    return 2.0 * w * u * (1.0 + w * u * u)
           - K * (u - 3.0 * u * u + 2.0 * a * a * u * u * u);
}

vec3 push_on_n(vec3 n, float S) {
    float z = n.z;
    return -(S + 2.0 * a * a * z * z) * n + vec3(0.0, 0.0, a * a * z);
}

// How fast the spinning hole drags the light around with it
float drag_speed(float u, float w) {
    return -a + a * (1.0 + w * u * u) / (1.0 - 2.0 * u + a * a * u * u);
}

// How fast time passes for us while the light travels
float time_speed(float u, float w, float z, float L) {
    float au2 = a * a * u * u;
    return (1.0 + au2) * (1.0 + w * u * u) / (u * u * (1.0 - 2.0 * u + au2))
           + a * L - a * a * (1.0 - z * z);
}

// Seen frequency / emitted frequency: Doppler and gravity together
float color_shift(float r, float L, float energy) {
    float r15 = r * sqrt(r);
    float orbit_speed = 1.0 / (r15 + a);
    float clock = (r15 + a) / (pow(r, 0.75) * sqrt(r15 - 3.0 * sqrt(r) + 2.0 * a));
    return 1.0 / (energy * clock * (1.0 - orbit_speed * L));
}

// Where the star was when the light went past (delay is negative: the past)
vec3 star_place(float drag, float delay) {
    float orbit_speed = 1.0 / (star_r * sqrt(star_r) + a);
    float phi = star_phi + orbit_speed * delay - drag;
    return star_r * vec3(cos(phi), sin(phi), 0.0);
}

// Light goes from A to B, both measured from the star's centre.
// Returns how far along it touches the star, from 0 to 1. 2 means it misses.
float meet_star(vec3 A, vec3 B) {
    vec3 d = B - A;
    float dd = dot(d, d);
    float Ad = dot(A, d);
    float inside = Ad * Ad - dd * (dot(A, A) - star_size * star_size);
    if (inside < 0.0) return 2.0;
    float part = (-Ad - sqrt(inside)) / dd;
    return (part >= 0.0 && part <= 1.0) ? part : 2.0;
}

void main() {
    // --- Which way does this pixel look? ---
    vec2 p = 2.0 * gl_FragCoord.xy / size - 1.0;
    float x = p.x * zoom;
    float y = p.y * zoom * size.y / size.x;
    float len = sqrt(1.0 + x * x + y * y);
    float n_r = 1.0 / len;
    float n_theta = y / len;
    float n_phi = -x / len;

    // --- Kerr metric at the camera (same as start_ray in the other file) ---
    float r = cam_r;
    float s = sin(cam_theta);
    float c = cos(cam_theta);
    float sigma = r * r + a * a * c * c;
    float delta = r * r - 2.0 * r + a * a;
    float A = (r * r + a * a) * (r * r + a * a) - delta * a * a * s * s;
    float ring_size = sqrt(A / sigma) * s;
    float energy = sqrt(sigma * delta / A) + 2.0 * a * r / A * ring_size * n_phi;
    float L = ring_size * n_phi / energy;

    // --- Starting position and speed ---
    float u = 1.0 / r;
    float v_u = -sqrt(sigma * delta) * n_r / energy / (r * r);
    vec3 n = vec3(s, 0.0, c);
    vec3 v_n = sqrt(sigma) * n_theta / energy * vec3(c, 0.0, -s)
               + vec3(0.0, L / s, 0.0);

    // --- Numbers that never change along the ray ---
    float S = dot(v_n, v_n) - a * a * c * c;
    float K = S - 2.0 * a * L + a * a;
    float w = a * a - a * L;

    // Minus: back in time. The 60 keeps steps small enough for rays aimed
    // straight at the hole, so they can't jump over the star.
    float dt = -step_size / sqrt(60.0 + abs(S));
    float drag = 0.0;
    float delay = 0.0;

    for (int i = 0; i < max_steps; i++) {
        float old_u = u;
        vec3 old_n = n;
        float old_drag = drag;
        float old_delay = delay;
        float drag_before = drag_speed(u, w);
        float time_before = time_speed(u, w, n.z, L);

        // Half a push, a full move, then the other half push (leapfrog)
        v_u += 0.5 * dt * push_on_u(u, K, w);
        v_n += 0.5 * dt * push_on_n(n, S);
        u += dt * v_u;
        n += dt * v_n;

        if (u > u_max) {            // fell in
            result = vec4(0.0);
            return;
        }
        if (u <= 0.0) {             // 1/r = 0: the ray reached infinity
            n = normalize(n - u / v_u * v_n);   // went slightly too far
            result = vec4(-1.0, acos(clamp(n.z, -1.0, 1.0)),
                          atan(n.y, n.x) + drag, 0.0);
            return;
        }

        v_u += 0.5 * dt * push_on_u(u, K, w);
        v_n += 0.5 * dt * push_on_n(n, S);
        drag += 0.5 * dt * (drag_before + drag_speed(u, w));
        delay += 0.5 * dt * (time_before + time_speed(u, w, n.z, L));

        // Did we touch the star? Only check when we are at the right distance
        float star_part = 2.0;
        vec3 A, B;
        if (star_size > 0.0 && max(u, old_u) > 1.0 / (star_r + star_size)
                            && min(u, old_u) < 1.0 / (star_r - star_size)) {
            A = old_n / old_u - star_place(old_drag, old_delay);
            B = n / u - star_place(drag, delay);
            star_part = meet_star(A, B);
        }

        // Did we cross the flat plane where the disk lives?
        if ((old_n.z > 0.0) != (n.z > 0.0)) {
            float part = old_n.z / (old_n.z - n.z);
            float r_hit = 1.0 / mix(old_u, u, part);
            if (r_hit > disk_in && r_hit < disk_out && part < star_part) {
                vec3 hit = mix(old_n, n, part);
                result = vec4(r_hit,
                              atan(hit.y, hit.x) + mix(old_drag, drag, part),
                              color_shift(r_hit, L, energy),
                              mix(old_delay, delay, part));
                return;
            }
        }

        if (star_part <= 1.0) {
            vec3 surface = normalize(mix(A, B, star_part));
            float facing = -dot(surface, normalize(B - A));
            result = vec4(-2.0, facing, color_shift(star_r, L, energy), 0.0);
            return;
        }
    }
    result = vec4(0.0);             // stuck circling the hole: dark
}
"""

PAINT = """
#version 330 core
uniform sampler2D rays;     // what TRACE wrote down
uniform sampler2D sky;
uniform float a;
uniform float disk_in;
uniform float disk_kelvin;
uniform float exposure;
uniform float cam_phi;
uniform float now;
uniform int patches_on;
uniform float star_kelvin;
uniform float star_brightness;
out vec4 color;

const float PI = 3.14159265;

float random(float i, float j) {
    return fract(sin(i * 12.9898 + j * 78.233) * 43758.5453);
}

// The disk is cut into thin rings. Each ring has its own random bright
// patches and turns at its own correct speed: fast inside, slow outside.
float one_ring(float ring, float width, float count, float phi, float t) {
    float r = exp(ring * width);
    float orbit_speed = 1.0 / (r * sqrt(r) + a);
    float x = fract((phi - orbit_speed * t) / (2.0 * PI)) * count;
    float i = floor(x);
    float blend = smoothstep(0.0, 1.0, x - i);
    return mix(random(ring, i), random(ring, mod(i + 1.0, count)), blend);
}

float patches(float r, float width, float count, float phi, float t) {
    float x = log(r) / width;
    float ring = floor(x);
    float blend = smoothstep(0.0, 1.0, x - ring);
    return mix(one_ring(ring, width, count, phi, t),
               one_ring(ring + 1.0, width, count, phi, t), blend);
}

// Thin-disk temperature, scaled so the hottest ring equals 1
float disk_temperature(float r) {
    float r_hot = disk_in * 49.0 / 36.0;
    float t = pow((1.0 - sqrt(disk_in / r)) / (r * r * r), 0.25);
    float t_hot = pow((1.0 - sqrt(disk_in / r_hot)) / (r_hot * r_hot * r_hot), 0.25);
    return t / t_hot;
}

// Planck's law for red, green and blue light
vec3 glow(float kelvin) {
    vec3 wavelength = vec3(610.0, 550.0, 465.0);
    return pow(550.0 / wavelength, vec3(5.0))
           / (exp(1.4388e7 / (wavelength * kelvin)) - 1.0);
}

void main() {
    vec4 ray = texelFetch(rays, ivec2(gl_FragCoord.xy), 0);
    vec3 light = vec3(0.0);

    if (ray.x > 0.0) {                              // disk
        float r = ray.x;
        float kelvin = disk_kelvin * disk_temperature(r);
        if (patches_on == 1) {
            float phi = ray.y + cam_phi;
            float t = now + ray.w;                  // when the light left
            float bright = 0.6 * patches(r, 0.13, 7.0, phi, t)
                         + 0.4 * patches(r, 0.05, 19.0, phi, t);
            kelvin *= 0.78 + 0.44 * bright;
        }
        kelvin = max(kelvin * ray.z, 300.0);        // ray.z = colour shift
        light = glow(kelvin) / glow(disk_kelvin).g;
    } else if (ray.x < -1.5) {                      // star, dimmer at its edge
        light = star_brightness * glow(star_kelvin * ray.z) / glow(star_kelvin).g;
        light *= 0.15 + 0.85 * ray.y;
    } else if (ray.x < 0.0) {                       // sky
        vec2 where = vec2((ray.z + cam_phi) / (2.0 * PI), ray.y / PI);
        light = textureLod(sky, where, 0.0).rgb;
    }

    // Squash the huge brightness range so a screen can show it
    light *= exposure;
    light = light / (1.0 + light);
    color = vec4(pow(light, vec3(1.0 / 2.2)), 1.0);
}
"""

# The grid is a funnel-shaped surface. We only colour the lines on it.
GRID_PLACE = """
#version 330 core
in vec3 place;              // a point on the funnel, z is up
uniform float cam_r;
uniform float cam_theta;
uniform float cam_phi;
uniform float zoom;
uniform float shape;        // picture height / width
out vec2 flat_place;

void main() {
    float s = sin(cam_theta), c = cos(cam_theta);
    vec2 spin_dir = vec2(cos(cam_phi), sin(cam_phi));
    // The camera's own three directions
    vec3 outward = vec3(s * spin_dir, c);
    vec3 up = vec3(-c * spin_dir, s);
    vec3 right = vec3(-spin_dir.y, spin_dir.x, 0.0);
    float depth = cam_r - dot(place, outward);
    gl_Position = vec4(dot(place, right) / zoom,
                       dot(place, up) / (zoom * shape), 0.0, depth);
    flat_place = place.xy;
}
"""

GRID_COLOR = """
#version 330 core
in vec2 flat_place;
uniform sampler2D rays;
uniform int from_above;
uniform float line_width;
out vec4 color;

void main() {
    // Seen from above, the disk and the hole hide the grid behind them
    float kind = texelFetch(rays, ivec2(gl_FragCoord.xy), 0).x;
    if (from_above == 1 && kind != -1.0) discard;

    vec2 squares = flat_place / 2.5;
    vec2 pixel = fwidth(squares);                   // size of one pixel here
    vec2 away = abs(fract(squares - 0.5) - 0.5) / pixel;
    float line = 1.0 - smoothstep(0.0, line_width, min(away.x, away.y));
    line *= 1.0 - smoothstep(0.15, 0.6, max(pixel.x, pixel.y) * line_width);
    line *= 1.0 - smoothstep(30.0, 45.0, length(flat_place));
    color = vec4(0.35, 0.75, 1.0, 0.6 * line);
}
"""

SHOW = """
#version 330 core
uniform sampler2D picture;
uniform vec4 area;          // where the picture goes: x, y, width, height
out vec4 color;
void main() {
    color = texture(picture, (gl_FragCoord.xy - area.xy) / area.zw);
}
"""


# ---------------- PYTHON SIDE: talking to the graphics chip ----------------

RINGS, SPOKES = 120, 180


def make_target(ctx, size, kind, smooth):
    """An invisible picture that a graphics program can draw into."""
    texture = ctx.texture(size, 4, dtype=kind)
    look = moderngl.LINEAR if smooth else moderngl.NEAREST
    texture.filter = (look, look)
    return SimpleNamespace(size=size, texture=texture,
                           buffer=ctx.framebuffer([texture]))


def set_up_graphics(ctx):
    gpu = SimpleNamespace(ctx=ctx)
    for name, code in [("trace", TRACE), ("paint", PAINT), ("show", SHOW)]:
        program = ctx.program(COVER_EVERYTHING, code)
        setattr(gpu, name, program)
        setattr(gpu, name + "_all", ctx.vertex_array(program, []))

    # The funnel is built from triangles between rings and spokes
    gpu.grid = ctx.program(GRID_PLACE, GRID_COLOR)
    gpu.grid_points = ctx.buffer(reserve=RINGS * SPOKES * 3 * 4)
    corner = np.arange((RINGS - 1) * SPOKES)
    beside = corner - corner % SPOKES + (corner + 1) % SPOKES
    triangles = np.stack([corner, beside, corner + SPOKES,
                          beside, beside + SPOKES, corner + SPOKES], axis=1)
    gpu.grid_all = ctx.vertex_array(
        gpu.grid, [(gpu.grid_points, "3f", "place")],
        ctx.buffer(triangles.astype("i4").tobytes()))
    gpu.grid_spin = None

    sky = make_sky().astype("f2")
    gpu.sky = ctx.texture((sky.shape[1], sky.shape[0]), 3, sky.tobytes(),
                          dtype="f2", alignment=1)
    gpu.sky.filter = (moderngl.LINEAR, moderngl.LINEAR)
    gpu.sky.repeat_y = False

    # For each size: one target for the ray notes, one for the colours
    gpu.rays, gpu.pictures = {}, {}
    for size in MOVING_SIZES + [STILL_SIZE]:
        gpu.rays[size] = make_target(ctx, size, "f4", smooth=False)
        gpu.pictures[size] = make_target(ctx, size, "f1", smooth=True)
    return gpu


def trace(gpu, view, size, step, strip=0, strips=1):
    """Run TRACE on the whole picture, or on just one horizontal strip."""
    p = gpu.trace
    p["size"] = size
    p["zoom"] = np.tan(np.radians(FIELD_OF_VIEW) / 2)
    p["a"] = view.spin
    p["cam_r"] = view.distance
    # The tiny extra keeps us from sitting exactly inside the flat disk at 90
    p["cam_theta"] = np.radians(view.angle + 0.03)
    p["disk_in"] = disk_inner_radius(view.spin)
    p["disk_out"] = DISK_OUTER if view.disk else 0.0
    p["u_max"] = 1 / (horizon_radius(view.spin) * 1.005)
    p["step_size"] = step
    p["max_steps"] = int(50 / step)
    p["star_r"] = STAR_DISTANCE
    p["star_size"] = STAR_SIZE if view.star else 0.0
    star_speed = 1 / (STAR_DISTANCE**1.5 + view.spin)
    p["star_phi"] = (2.5 + star_speed * view.clock - view.turn) % (2 * np.pi)

    width, height = size
    bottom = height * strip // strips
    top = height * (strip + 1) // strips
    target = gpu.rays[size].buffer
    target.use()
    target.scissor = (0, bottom, width, top - bottom)
    gpu.trace_all.render(moderngl.TRIANGLES, vertices=3)


def paint(gpu, view, size):
    p = gpu.paint
    p["a"] = view.spin
    p["disk_in"] = disk_inner_radius(view.spin)
    p["disk_kelvin"] = DISK_TEMPERATURE
    p["exposure"] = view.exposure
    p["cam_phi"] = view.turn
    p["now"] = view.clock
    p["patches_on"] = int(view.patches)
    p["star_kelvin"] = STAR_TEMPERATURE
    p["star_brightness"] = STAR_BRIGHTNESS
    p["rays"] = 0
    p["sky"] = 1
    gpu.rays[size].texture.use(0)
    gpu.sky.use(1)
    gpu.pictures[size].buffer.use()
    gpu.paint_all.render(moderngl.TRIANGLES, vertices=3)


def funnel_points(spin):
    """
    The shape of space around the hole (an "embedding diagram").
    Moving outwards, real distances grow faster than the circles do.
    A flat sheet can't do that, so the sheet has to bend downwards.
    """
    outer_horizon = 1 + np.sqrt(1 - spin**2)
    inner_horizon = 1 - np.sqrt(1 - spin**2)
    s = np.linspace(0, np.sqrt(GRID_SIZE - outer_horizon), RINGS)
    r = outer_horizon + s**2                   # packs rings near the hole

    circle = np.sqrt(r**2 + spin**2 + 2 * spin**2 / r)   # true circle size
    circle_growth = 2 * s * (r - spin**2 / r**2) / circle
    distance_growth = 2 * r / np.sqrt(r - inner_horizon)
    slope = np.sqrt(np.maximum(distance_growth**2 - circle_growth**2, 0))
    height = np.zeros(RINGS)
    height[1:] = np.cumsum((slope[1:] + slope[:-1]) / 2 * np.diff(s))
    height = GRID_DEPTH * (height - height[-1]) - GRID_DROP

    phi = np.linspace(0, 2 * np.pi, SPOKES, endpoint=False)
    points = np.zeros((RINGS, SPOKES, 3), "f4")
    points[:, :, 0] = circle[:, None] * np.cos(phi)
    points[:, :, 1] = circle[:, None] * np.sin(phi)
    points[:, :, 2] = height[:, None]
    return points


def draw_grid(gpu, view, size):
    if gpu.grid_spin != view.spin:             # spin changed: new funnel
        gpu.grid_points.write(funnel_points(view.spin).tobytes())
        gpu.grid_spin = view.spin
    p = gpu.grid
    p["cam_r"] = view.distance
    p["cam_theta"] = np.radians(view.angle)
    p["cam_phi"] = view.turn
    p["zoom"] = np.tan(np.radians(FIELD_OF_VIEW) / 2)
    p["shape"] = size[1] / size[0]
    p["from_above"] = int(view.angle < 90)
    p["line_width"] = 1.3 * size[0] / 1280
    p["rays"] = 0
    gpu.rays[size].texture.use(0)
    gpu.pictures[size].buffer.use()
    gpu.ctx.enable(moderngl.BLEND)
    gpu.grid_all.render(moderngl.TRIANGLES)
    gpu.ctx.disable(moderngl.BLEND)


def show(gpu, size, window_size):
    """Put the picture in the window, with black bars if the shape differs."""
    w, h = window_size
    scale = min(w / size[0], h / size[1])
    pic_w, pic_h = int(size[0] * scale), int(size[1] * scale)
    area = ((w - pic_w) // 2, (h - pic_h) // 2, pic_w, pic_h)

    screen = gpu.ctx.screen
    screen.use()
    screen.viewport = (0, 0, w, h)
    screen.clear(0, 0, 0)
    screen.viewport = area
    gpu.show["area"] = area
    gpu.show["picture"] = 0
    gpu.pictures[size].texture.use(0)
    gpu.show_all.render(moderngl.TRIANGLES, vertices=3)


def save_picture(gpu, size):
    width, height = size
    data = gpu.pictures[size].texture.read()
    image = np.frombuffer(data, np.uint8).reshape(height, width, 4)
    name = time.strftime("live_%H%M%S.png")
    plt.imsave(name, image[::-1, :, :3].copy())   # the chip stores rows upside down
    print(f"Saved {name}")


# ---------------- MOUSE AND KEYBOARD ----------------

def starting_view():
    return SimpleNamespace(
        spin=0.95, distance=50.0, angle=82.0, turn=0.0, exposure=15.0,
        clock=0.0, paused=False, quality=1,
        star=True, disk=True, grid=False, patches=True,
        rays_changed=True, save=False)


def connect_controls(window, view):
    mouse = SimpleNamespace(x=0.0, y=0.0)

    def on_mouse_move(window, x, y):
        dx, dy = x - mouse.x, y - mouse.y
        mouse.x, mouse.y = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) != glfw.PRESS:
            return
        # Sideways is free without the star: the hole looks the same all round
        view.turn -= 0.006 * dx
        if view.star:
            view.rays_changed = True
        if dy != 0:
            view.angle = float(np.clip(view.angle - 0.25 * dy, 3, 177))
            view.rays_changed = True

    def on_scroll(window, dx, dy):
        distance = view.distance * np.exp(-0.05 * dy)
        view.distance = float(np.clip(distance, 5, 200))
        view.rays_changed = True

    def on_key(window, key, code, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            view.paused = not view.paused
        elif key == glfw.KEY_P:
            view.patches = not view.patches
        elif key == glfw.KEY_G:
            view.grid = not view.grid
        elif key == glfw.KEY_T:
            view.star = not view.star
            view.rays_changed = True
        elif key == glfw.KEY_D:
            view.disk = not view.disk
            view.rays_changed = True
        elif key == glfw.KEY_S:
            view.save = True
        elif key == glfw.KEY_R:
            quality = view.quality
            view.__dict__.update(starting_view().__dict__)
            view.quality = quality
        elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
            view.quality = key - glfw.KEY_1
            view.rays_changed = True

    glfw.set_cursor_pos_callback(window, on_mouse_move)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_key_callback(window, on_key)


def read_held_keys(window, view, seconds):
    """Arrow keys work for as long as you hold them down."""
    def held(key):
        return glfw.get_key(window, key) == glfw.PRESS

    change = 0.3 * seconds * (held(glfw.KEY_UP) - held(glfw.KEY_DOWN))
    if change != 0:
        spin = float(np.clip(view.spin + change, 0, 0.99))
        if spin != view.spin:
            view.spin = spin
            view.rays_changed = True

    brighter = held(glfw.KEY_RIGHT) - held(glfw.KEY_LEFT)
    exposure = view.exposure * np.exp(1.5 * seconds * brighter)
    view.exposure = float(np.clip(exposure, 0.2, 500))


# ---------------- MAIN LOOP ----------------

def open_window():
    if not glfw.init():
        raise RuntimeError("Could not start the window system")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)   # macOS insists
    window = glfw.create_window(1280, 720, "Black hole", None, None)
    if not window:
        raise RuntimeError("Could not open a window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    return window


def main():
    window = open_window()
    print("Making the sky...")
    gpu = set_up_graphics(moderngl.create_context(require=330))
    print("Graphics chip:", gpu.ctx.info["GL_RENDERER"])

    view = starting_view()
    connect_controls(window, view)

    strips_done = 0             # how much of the sharp picture is ready
    last_change = 0.0
    last_time = glfw.get_time()
    title_time, title_frames = last_time, 0
    moving_time, moving_frames, was_moving = 0.0, 0, False

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        seconds = now - last_time
        last_time = now
        if was_moving:
            moving_time += seconds
            moving_frames += 1

        glfw.poll_events()
        read_held_keys(window, view, min(seconds, 0.1))
        if not view.paused:
            view.clock += TIME_SPEED * min(seconds, 0.1)
            if view.star:
                view.rays_changed = True       # the star has moved

        # 1. TRACE: quick picture while moving, sharp one when still
        moving_size = MOVING_SIZES[view.quality]
        was_moving = view.rays_changed
        if view.rays_changed:
            trace(gpu, view, moving_size, MOVING_STEP)
            view.rays_changed = False
            strips_done = 0
            last_change = now
        elif strips_done < STRIPS and now - last_change > 0.15:
            trace(gpu, view, STILL_SIZE, STILL_STEP, strips_done, STRIPS)
            strips_done += 1

        # 2. PAINT and 3. SHOW
        size = STILL_SIZE if strips_done == STRIPS else moving_size
        paint(gpu, view, size)
        if view.grid:
            draw_grid(gpu, view, size)
        show(gpu, size, glfw.get_framebuffer_size(window))
        glfw.swap_buffers(window)

        if view.save:
            save_picture(gpu, size)
            view.save = False

        title_frames += 1
        if now - title_time > 0.5:
            fps = title_frames / (now - title_time)
            title_time, title_frames = now, 0
            sharp = "sharp" if size == STILL_SIZE else f"{size[1]}p"
            glfw.set_window_title(window, (
                f"Black hole | {fps:.0f} fps, {sharp} | spin {view.spin:.2f} | "
                f"distance {view.distance:.0f} | angle {view.angle:.0f}"))

        # Don't run faster than needed: saves battery and heat
        spare = 1 / MAX_FPS - (glfw.get_time() - now)
        if spare > 0:
            time.sleep(spare)

    if moving_frames > 0:
        print(f"While moving: {moving_frames / moving_time:.0f} fps on average "
              f"({moving_frames} frames)")
    glfw.terminate()


if __name__ == "__main__":
    main()
