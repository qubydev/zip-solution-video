import math
import numbers
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from utils import ZipSolver

GRID_SIZE = 6
CELL = 160
PAD = 80
W = H = GRID_SIZE * CELL + PAD * 2

BG = (245, 247, 250)
VISITED_BG = (169, 189, 243)
LINE_COLOR = (29, 64, 204)
LINE_ALPHA = 200
CIRCLE_BG = (30, 30, 30)
CIRCLE_TEXT = (255, 255, 255)
GRID_LINE = (210, 215, 225)
COMPLETED_LINE = (59, 149, 219)

TARGETS = {
    1: (2, 3),
    2: (3, 3),
    3: (2, 1),
    4: (4, 2),
    5: (3, 2),
    6: (2, 2),
    7: (1, 1),
    8: (4, 4),
    9: (3, 4),
    10: (1, 3),
}

FPS = 30
STEPS_PER_CELL = int(FPS * 0.3)
HOLD_FRAMES = FPS * 2


def cell_center(r, c):
    x = PAD + c * CELL + CELL // 2
    y = PAD + r * CELL + CELL // 2
    return x, y


def get_visited_cells(path_so_far, partial_end=None):
    visited = set()
    for i in range(len(path_so_far) - 1):
        r0, c0 = path_so_far[i]
        r1, c1 = path_so_far[i + 1]
        r0, c0, r1, c1 = int(r0), int(c0), int(r1), int(c1)
        if r0 == r1:
            for c in range(min(c0, c1), max(c0, c1) + 1):
                visited.add((r0, c))
        else:
            for r in range(min(r0, r1), max(r0, r1) + 1):
                visited.add((r, c0))

    if path_so_far:
        visited.add((int(path_so_far[0][0]), int(path_so_far[0][1])))

    if partial_end and path_so_far:
        r0, c0 = path_so_far[-1]
        r0, c0 = int(r0), int(c0)
        pr, pc = partial_end
        end_r, end_c = int(round(pr)), int(round(pc))

        if r0 == end_r:
            for c in range(min(c0, end_c), max(c0, end_c) + 1):
                visited.add((r0, c))
        else:
            for r in range(min(r0, end_r), max(r0, end_r) + 1):
                visited.add((r, c0))

    return visited


def draw_visited_cells(draw, visited_coords):
    for r, c in visited_coords:
        x0 = PAD + c * CELL
        y0 = PAD + r * CELL
        x1 = x0 + CELL
        y1 = y0 + CELL
        draw.rectangle([x0, y0, x1, y1], fill=VISITED_BG)


def draw_base(draw):
    for r in range(GRID_SIZE + 1):
        y = PAD + r * CELL
        draw.line([(PAD, y), (PAD + GRID_SIZE * CELL, y)], fill=GRID_LINE, width=2)
    for c in range(GRID_SIZE + 1):
        x = PAD + c * CELL
        draw.line([(x, PAD), (x, PAD + GRID_SIZE * CELL)], fill=GRID_LINE, width=2)


def draw_path_segment(img, points):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    all_pts = []

    for i in range(len(points)):
        if isinstance(points[i][0], float):
            r, c = points[i]
            x = PAD + c * CELL + CELL // 2
            y = PAD + r * CELL + CELL // 2
            all_pts.append((x, y))
        else:
            all_pts.append(cell_center(*points[i]))

    if len(all_pts) < 2:
        return img

    lw = int(CELL * 0.55)
    cap_r = lw // 2
    for i in range(len(all_pts) - 1):
        x0, y0 = all_pts[i]
        x1, y1 = all_pts[i + 1]
        d.line([(x0, y0), (x1, y1)], fill=(*LINE_COLOR, LINE_ALPHA), width=lw)

    for pt in all_pts:
        x, y = pt
        d.ellipse([x - cap_r, y - cap_r, x + cap_r, y + cap_r], fill=(*LINE_COLOR, LINE_ALPHA))

    result = Image.alpha_composite(img.convert("RGBA"), overlay)
    return result.convert("RGB")


def draw_numbers(img, numbers):
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=52)
    r_circle = int(CELL * 0.30)
    for num, (row, col) in numbers.items():
        cx, cy = cell_center(row, col)
        draw.ellipse(
            [cx - r_circle, cy - r_circle, cx + r_circle, cy + r_circle],
            fill=CIRCLE_BG,
        )
        txt = str(num)
        draw.text((cx, cy), txt, fill=CIRCLE_TEXT, font=font, anchor="mm")


def make_frame(path_so_far, partial_end=None):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    visited = get_visited_cells(path_so_far, partial_end)

    draw_visited_cells(draw, visited)
    draw_base(draw)

    pts = list(path_so_far)
    if partial_end:
        pts.append(partial_end)

    if len(pts) >= 2:
        img = draw_path_segment(img, pts)

    draw_numbers(img, TARGETS)
    return np.array(img)


def interpolate(p0, p1, t):
    r0, c0 = p0
    r1, c1 = p1
    return (r0 + (r1 - r0) * t, c0 + (c1 - c0) * t)


def generate_frames(path):
    frames = []
    static = make_frame([])
    for _ in range(FPS):
        frames.append(static)

    for seg_idx in range(len(path) - 1):
        p0 = path[seg_idx]
        p1 = path[seg_idx + 1]

        dist = abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
        steps = max(1, int(STEPS_PER_CELL * dist))

        for step in range(steps):
            t = step / steps
            mid = interpolate(p0, p1, t)
            frame = make_frame(path[: seg_idx + 1], partial_end=mid)
            frames.append(frame)

    final = make_frame(path)
    for _ in range(HOLD_FRAMES):
        frames.append(final)
    return frames


def main():
    print("Solving puzzle path...")
    solver = ZipSolver(grid_size=GRID_SIZE, solution_data=TARGETS)
    solved_path = solver.solve()
    print(f"Path found! Length: {len(solved_path)}")

    print("Generating frames...")
    frames = generate_frames(solved_path)
    print(f"Total frames: {len(frames)}")

    out = "zip_solution.mp4"
    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=10, pixelformat="yuv420p")
    for i, f in enumerate(frames):
        writer.append_data(f)
        if i % 30 == 0:
            print(f"  {i}/{len(frames)}")
    writer.close()
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()