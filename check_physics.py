"""
Is the physics right? Compares the code with exact formulas.

Run:  python check_physics.py

The first three checks run on the processor. The last one runs the graphics
chip version (black_hole_deep.py) and compares every ray with the slower,
separately written version in kerr_black_hole.py.
"""

import moderngl
import numpy as np

import black_hole_deep as deep
import kerr_black_hole as kerr
import light_bending_2d as flat


def check_infalling_gas():
    """
    Anything that moves must have a 4-velocity of length exactly -1.
    We check this for the gas that falls in from the last stable orbit.
    """
    print("\nFalling gas: length of the 4-velocity (exact: -1)")
    for a in [0.0, 0.5, 0.95]:
        last_orbit = kerr.disk_inner_radius(a)
        E, L = deep.last_orbit(a)
        worst = 0
        for r in np.linspace(kerr.horizon_radius(a) * 1.03, last_orbit * 0.9999, 100):
            delta = r**2 - 2 * r + a**2
            u_t = ((r**2 + a**2 + 2 * a**2 / r) * E - 2 * a * L / r) / delta
            u_phi = (2 * a * E / r + (1 - 2 / r) * L) / delta
            u_r = -np.sqrt(2 / (3 * last_orbit)) * (last_orbit / r - 1)**1.5
            length = (-(1 - 2 / r) * u_t**2 - 4 * a / r * u_t * u_phi
                      + (r**2 + a**2 + 2 * a**2 / r) * u_phi**2 + r**2 / delta * u_r**2)
            worst = max(worst, abs(length + 1))
        print(f"  spin {a:4.2f}  biggest error {worst:.1e}")


def check_fall_time():
    """How long does the falling camera take? There is an exact answer."""
    view = deep.starting_view()
    view.spin, view.distance, view.falling, view.movie = 0.0, 50.0, True, False
    tau = 0.0
    while not view.paused:
        tau += deep.TIME_SPEED / 60 * min(1.0, view.distance / 25)
        deep.move_time(view, 1 / 60)
    exact = 2 / 3 / np.sqrt(2) * (50**1.5 - view.distance**1.5)
    print(f"\nFalling from 50 to the horizon takes {tau:.2f}   exact: {exact:.2f}")


def check_graphics_chip():
    """Shoot the same rays with both versions. Do they end up at the same place?"""
    width, height = 192, 108
    gpu = deep.set_up_graphics(moderngl.create_standalone_context(require=330))
    print("\nGraphics chip vs processor: where do the rays end up in the sky?")
    for a, angle, distance in [(0.95, 80, 50.0), (0.0, 80, 50.0), (0.9, 60, 7.0)]:
        view = deep.starting_view()
        view.spin, view.angle, view.distance = a, angle, distance
        view.turn, view.wide = 0.0, True
        view.movie = view.disk = view.star = view.ship = False
        deep.trace(gpu, view, (width, height), deep.MOVING_STEP)
        data = deep.get_target(gpu, (width, height)).sky.read()
        chip = np.frombuffer(data, "f4").reshape(height, width, 4)

        theta0 = np.radians(angle + 0.03)          # deep.trace adds this 0.03
        zoom = deep.lens_zoom(view)
        errors, wrong = [], 0
        for row in range(0, height, 3):
            for col in range(0, width, 3):
                x = (2 * (col + 0.5) / width - 1) * zoom
                y = (2 * (row + 0.5) / height - 1) * zoom * height / width
                v_r, v_theta, L, Q, _ = kerr.start_ray(x, y, distance, theta0, a)
                fate, _, theta, phi = kerr.trace_ray(
                    distance, theta0, 0.0, v_r, v_theta, L, Q, a, 0.0, 0.0, 0.002)
                if (fate == kerr.ESCAPED) != (chip[row, col, 3] > 0):
                    wrong += 1
                elif fate == kerr.ESCAPED:
                    direction = [np.sin(theta) * np.cos(phi),
                                 np.sin(theta) * np.sin(phi), np.cos(theta)]
                    gap = np.linalg.norm(direction - chip[row, col, :3])
                    errors.append(np.degrees(gap))
        print(f"  spin {a:4.2f}  distance {distance:4.0f}   typical difference "
              f"{np.median(errors):.4f} degrees, wrong fate: {wrong} of "
              f"{wrong + len(errors)}")


if __name__ == "__main__":
    kerr.check_physics()
    print("\n2D light bending")
    flat.check_physics()
    check_infalling_gas()
    check_fall_time()
    check_graphics_chip()
