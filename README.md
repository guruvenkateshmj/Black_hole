# Black hole

Real-time ray tracing of a spinning (Kerr) black hole in Python. Fly around it,
change its spin, watch its gravity bend the sky, or fall in.

![A black hole with a glowing disk, in the movie look](images/movie.jpg)

Every pixel is a ray of light, followed backwards from the camera through curved
spacetime until it hits the glowing gas, escapes to the stars, or falls in. The
ray tracing runs on the graphics chip, so it works live on a laptop: about
57 fps at 720p on a MacBook Pro M4 (it is limited to 60).

| Gravity bends the whole sky | A flat grid, seen through bent light |
|---|---|
| ![Stars and galaxies stretched into arcs](images/lensing.jpg) | ![Grid lines wrapping around the hole](images/grid.jpg) |
| **The real look: one side is much brighter** | **Hovering near the horizon, looking out: the sky shrinks to a window** |
| ![The disk, bright on the left and dark on the right](images/real.jpg) | ![The sky squeezed into a small oval](images/hover.jpg) |

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/guruvenkateshmj/Black_hole.git
cd Black_hole
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python black_hole_deep.py
```

## What's inside

Start with the short ones: they hold the core physics.

| File | What it does |
|---|---|
| `light_bending_2d.py` | Light rays bending around a black hole, in 2D. Click to send out a flash of light. |
| `kerr_black_hole.py` | Makes one picture of a spinning black hole. Slow, simple and accurate. |
| `black_hole_live.py` | The same black hole, live on the graphics chip, with an orbiting star. |
| `black_hole_deep.py` | The full version: glowing gas, movie look, a small ship, and falling in. |
| `check_physics.py` | Compares everything with exact formulas. |

## Main controls (`black_hole_deep.py`)

| Key | |
|---|---|
| Drag / scroll | Move around / closer and further |
| Up / Down | Change the spin |
| **M** | Switch between the movie look and the real look |
| **F** | Fall in |
| **C** | Fly along with the ship |
| **G** / **L** | Grid in the disk plane / lines on the sky |
| **D** / **T** / **E** | Disk / planet or star / ship on and off |
| **V** / **O** | Look behind you / wide lens |
| Space / **S** | Pause and sharpen / save a picture |

The full list is at the top of the file.

## Is the physics right?

Run `python check_physics.py` to check it yourself.

| Test | This code | Exact |
|---|---|---|
| How close light can pass, no spin | 5.1962 | 5.1962 |
| ... spin 0.95, moving with the spin | 2.5823 | 2.5822 |
| ... spin 0.95, moving against it | 6.9165 | 6.9164 |
| Time to fall from r = 50 to the horizon | 165.29 | 165.27 |
| 4-velocity of the infalling gas | -1 (error below 1e-13) | -1 |

The graphics chip version and the processor version are written separately. Shooting
the same rays with both gives directions that typically differ by less than
0.005 degrees.

(Units: G = c = M = 1, so distances are in black hole masses.)

## How it works

In 2D, without spin, the exact path of light comes from one short equation:

$$\frac{d^2\vec{x}}{d\lambda^2} = -\frac{3h^2}{r^5}\,\vec{x}$$

where $h$ says how much the light is going *around* the hole. That is all of
`light_bending_2d.py`.

![Light rays bending around a black hole](images/light_bending_2d.jpg)

With spin, space itself gets dragged around. The code uses the conserved energy,
spin and Carter constant of each ray, and tracks $u = 1/r$ instead of $r$, which
stays accurate far away. On the graphics chip, the direction of the light is an
arrow instead of two angles, so nothing goes wrong at the poles.

## What is real, and what isn't

**Real:** light paths, lensing, frame dragging, Doppler and gravity colour shifts,
light delay, orbit speeds, gas falling inside the last stable orbit, and the view of
a falling camera.

**Made up:** the sky (with stars and galaxies drawn far too big, so you can see them
stretch), cloud shapes, disk temperature and thickness, and the ship and its size.

**The movie look bends the truth on purpose.** It switches off the colour shifts, so
both sides of the disk look the same. Press **M** to see the difference.

## Credits

- [Simulating Black Holes in C++](https://www.youtube.com/watch?v=8-B6ryuBkCM) by
  kavan, for the idea of the orbiting star, the grid and the 2D view
- James, von Tunzelmann, Franklin and Thorne (2015),
  [Gravitational lensing by spinning black holes in astrophysics, and in the movie
  Interstellar](https://arxiv.org/abs/1502.03808), for the movie look
- Mummery and Balbus (2022),
  [Inspirals from the innermost stable circular orbit of Kerr black
  holes](https://arxiv.org/abs/2209.03579), for the speed of the infalling gas

Built with [Claude](https://claude.ai), which wrote most of the code.

MIT licence.
