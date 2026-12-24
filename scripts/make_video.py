"""Side-by-side demo video (random | expert | BC) on unseen test seeds, rendered headless."""
import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pickplace.bc import BCPolicy
from pickplace.env import make_env, seeds
from pickplace.policies import RandomPolicy, ScriptedExpert
from pickplace.rollout import run_episode

PANEL = 320


def font(size):
    for f in ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(frame, title, sub, result=None):
    im = Image.fromarray(frame).resize((PANEL, PANEL), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, PANEL, 40], fill=(255, 255, 255))
    d.text((8, 3), title, fill=(25, 25, 25), font=font(15))
    d.text((8, 22), sub, fill=(102, 102, 102), font=font(11))
    if result is not None:
        ok, dist = result
        txt = f"{'SUCCESS' if ok else 'FAIL'}  goal dist {dist * 100:.1f} cm"
        d.rectangle([0, PANEL - 24, PANEL, PANEL], fill=(0, 138, 23) if ok else (200, 40, 40))
        d.text((8, PANEL - 20), txt, fill=(255, 255, 255), font=font(13))
    return np.asarray(im)


def clip(env, policies, seed, cond_label, **kw):
    runs = []
    for p in policies:
        fr = []
        r = run_episode(env, p, seed, frames=fr, **kw)
        runs.append((p, fr, r))
    frames = []
    n = max(len(fr) for _, fr, _ in runs)
    for t in range(n + 12):  # hold the last frame ~0.5 s
        last = t >= n - 1
        panels = [annotate(fr[min(t, len(fr) - 1)], p.title, f"seed {seed} · {cond_label} · step {min(t, 50)}",
                           (r["success"], r["final_goal_dist"]) if last else None) for p, fr, r in runs]
        frames.append(np.concatenate(panels, axis=1))
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=3)
    a = ap.parse_args()
    env = make_env(render=True)
    rnd, exp_, bc = RandomPolicy(), ScriptedExpert(), BCPolicy.load("checkpoints/bc.pt")
    rnd.title, exp_.title, bc.title = "Random", "Scripted expert", "BC MLP (200 demos)"
    pols = [rnd, exp_, bc]
    frames = []
    for s in seeds("test", a.clips):
        frames += clip(env, pols, s, "nominal")
    frames += clip(env, pols, seeds("test", 4)[3], "obs noise 10 mm", obs_noise=0.01)
    env.close()
    imageio.mimsave("results/demo.mp4", frames, fps=25, codec="libx264", quality=7, macro_block_size=16)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in frames[::2]]
    imageio.mimsave("results/demo.gif", small, duration=80, loop=0)
    print(f"{len(frames)} frames -> results/demo.mp4, results/demo.gif")
