"""
Watch light bend around a black hole, in 2D.

Run:  python light_bending_2d.py

  click anywhere   send out a flash of light from that point
  B                back to the beam from the left
  N                show / hide what Newton would predict (dotted)
  R                replay

Units: G = c = M = 1, so the event horizon is at a distance of 2.
This black hole does not spin.
"""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

# ---------------- SETTINGS: play with these ----------------
BEAM_RAYS = 27
FLASH_RAYS = 60
STEP = 0.05            # smaller = more accurate but slower
STEPS = 1400
STEPS_PER_FRAME = 4    # bigger = faster animation
VIEW = 18              # how far you can see in each direction
# -----------------------------------------------------------

HORIZON = 2.0                    # nothing gets out from here
LIGHT_RING = 3.0                 # light can circle here, but only just
EDGE = 3 * np.sqrt(3)            # 5.196: aim closer than this and light falls in

BLUE, ORANGE, GREY = "#4da3ff", "#ff8c42", "#9a9aa5"


# ---------------- PART 1: how light moves ----------------

def einstein(pos, vel):
    """
    The exact pull on light near a black hole that doesn't spin.
    h says how much the light is going AROUND the hole. Light aimed
    straight at the centre has h = 0 and is not bent at all.
    """
    r = np.hypot(pos[0], pos[1])
    h = pos[0] * vel[1] - pos[1] * vel[0]
    return -3 * h**2 * pos / r**5


def newton(pos, vel):
    """Ordinary gravity, as if light were a tiny fast ball."""
    r = np.hypot(pos[0], pos[1])
    return -pos / r**3


def rk4_step(pos, vel, pull, dt):
    """
    One step forward. RK4 looks at the pull 4 times: at the start,
    twice in the middle and once at the end. Then it takes an average.
    """
    p1, v1 = vel, pull(pos, vel)
    p2, v2 = vel + dt/2 * v1, pull(pos + dt/2 * p1, vel + dt/2 * v1)
    p3, v3 = vel + dt/2 * v2, pull(pos + dt/2 * p2, vel + dt/2 * v2)
    p4, v4 = vel + dt * v3, pull(pos + dt * p3, vel + dt * v3)
    new_pos = pos + dt/6 * (p1 + 2*p2 + 2*p3 + p4)
    new_vel = vel + dt/6 * (v1 + 2*v2 + 2*v3 + v4)
    return new_pos, new_vel


def trace(pos, vel, pull, dt, steps):
    """
    Follow many rays at once. pos and vel have 2 rows (x and y) and one
    column per ray. Returns every position, the last velocity, who fell in.
    """
    paths = np.zeros((steps + 1, 2, pos.shape[1]))
    paths[0] = pos
    fell_in = np.hypot(pos[0], pos[1]) <= HORIZON
    for i in range(steps):
        new_pos, new_vel = rk4_step(pos, vel, pull, dt)
        # Rays that fell in stay where they are
        pos = np.where(fell_in, pos, new_pos)
        vel = np.where(fell_in, vel, new_vel)
        fell_in = fell_in | (np.hypot(pos[0], pos[1]) <= HORIZON)
        paths[i + 1] = pos
    return paths, vel, fell_in


# ---------------- PART 2: where the light starts ----------------

def beam(aims, pull):
    """
    Parallel rays from very far left. "aim" is how far off-centre each one
    is. We skip ahead in big steps until the light is close to the hole.
    """
    aims = np.array(aims, float)
    pos = np.array([np.full(len(aims), -1000.0), aims])
    vel = np.array([np.ones(len(aims)), np.zeros(len(aims))])
    paths, vel, _ = trace(pos, vel, pull, 1.0, 980)
    return paths[-1], vel


def flash(x, y, pull):
    """Light going out in every direction from one point."""
    angle = np.linspace(0, 2 * np.pi, FLASH_RAYS, endpoint=False)
    r = np.hypot(x, y)
    out = np.array([[x / r], [y / r]])       # arrow pointing away from the hole
    side = np.array([[-y / r], [x / r]])     # arrow pointing around the hole
    # Space is stretched near the hole, so the two directions differ
    stretch = 1 / np.sqrt(1 - HORIZON / r) if pull is einstein else 1.0
    vel = out * np.cos(angle) + side * np.sin(angle) * stretch
    pos = np.array([np.full(FLASH_RAYS, x), np.full(FLASH_RAYS, y)])
    return pos, vel


# ---------------- PART 3: is the physics right? ----------------

def check_physics():
    # 1. Where is the edge between "falls in" and "escapes"?
    aims = np.linspace(5.19, 5.20, 1001)
    pos, vel = beam(aims, einstein)
    _, _, fell_in = trace(pos, vel, einstein, STEP, STEPS)
    print(f"Edge of falling in:   {aims[fell_in].max():.4f}"
          f"   exact: {EDGE:.4f}")

    # 2. How much does light bend when it passes far away (aim = 100)?
    bend = []
    for pull in [einstein, newton]:
        pos = np.array([[-20000.0], [100.0]])
        vel = np.array([[1.0], [0.0]])
        _, vel, _ = trace(pos, vel, pull, 5.0, 8000)
        bend.append(np.degrees(-np.arctan2(vel[1, 0], vel[0, 0])))
    print(f"Bending far away:     Einstein {bend[0]:.2f} degrees, "
          f"Newton {bend[1]:.2f} degrees ({bend[0] / bend[1]:.2f}x)")


# ---------------- PART 4: the animation ----------------

def make_window():
    plt.rcParams["keymap.home"] = []         # we use R ourselves
    fig, ax = plt.subplots(figsize=(9, 9), facecolor="#0b0d14")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.94)
    ax.set_facecolor("#0b0d14")
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    ax.add_patch(plt.Circle((0, 0), HORIZON, facecolor="black",
                            edgecolor="white", linewidth=1.5, zorder=5))
    ax.add_patch(plt.Circle((0, 0), LIGHT_RING, fill=False, linestyle="--",
                            edgecolor=GREY, linewidth=1, zorder=4))
    fig.text(0.5, 0.025, "blue: escapes    orange: falls in    "
             "dashed circle: light can orbit here    "
             "keys: click, B, N, R", color=GREY, ha="center", fontsize=11)
    return fig, ax


def main():
    check_physics()
    fig, ax = make_window()
    now = SimpleNamespace(frame=0, show_newton=False, start=None,
                          paths=None, newton_paths=None,
                          lines=[], newton_lines=[], dots=None)

    def fire(start):
        """Work out all the paths, then play them from the beginning."""
        now.start = start
        pos, vel = start(einstein)
        now.paths, _, fell_in = trace(pos, vel, einstein, STEP, STEPS)
        pos, vel = start(newton)
        now.newton_paths, _, _ = trace(pos, vel, newton, STEP, STEPS)

        for old in now.lines + now.newton_lines:
            old.remove()
        if now.dots is not None:
            now.dots.remove()
        colors = [ORANGE if fell else BLUE for fell in fell_in]
        now.lines = [ax.plot([], [], color=c, linewidth=1.3)[0] for c in colors]
        now.newton_lines = [ax.plot([], [], color=GREY, linewidth=1,
                                    linestyle=":")[0] for c in colors]
        now.dots = ax.scatter(pos[0], pos[1], s=9, c="white", zorder=6)
        now.frame = 0
        ax.set_title(f"{len(colors)} rays: {fell_in.sum()} fall in, "
                     f"{(~fell_in).sum()} escape", color="white", fontsize=14)
        fig.canvas.draw_idle()

    def fire_beam():
        # Evenly spaced, plus two rays aimed almost exactly at the edge
        aims = list(np.linspace(-13, 13, BEAM_RAYS)) + [EDGE + 0.001, -EDGE - 0.001]
        fire(lambda pull: beam(aims, pull))

    def on_click(event):
        if event.inaxes is not ax:
            return
        if np.hypot(event.xdata, event.ydata) < HORIZON * 1.05:
            print("That's inside the black hole: no light gets out of there")
            return
        fire(lambda pull: flash(event.xdata, event.ydata, pull))

    def on_key(event):
        if event.key == "b":
            fire_beam()
        elif event.key == "r":
            now.frame = 0
        elif event.key == "n":
            now.show_newton = not now.show_newton

    def draw_frame(_):
        now.frame = min(now.frame + STEPS_PER_FRAME, STEPS)
        end = now.frame + 1
        for i, line in enumerate(now.lines):
            line.set_data(now.paths[:end, 0, i], now.paths[:end, 1, i])
        for i, line in enumerate(now.newton_lines):
            line.set_visible(now.show_newton)
            line.set_data(now.newton_paths[:end, 0, i],
                          now.newton_paths[:end, 1, i])
        now.dots.set_offsets(now.paths[now.frame].T)
        return now.lines + now.newton_lines + [now.dots]

    fire_beam()
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    animation = FuncAnimation(fig, draw_frame, interval=20, blit=True,
                              cache_frame_data=False)
    plt.show()
    return animation


if __name__ == "__main__":
    main()
