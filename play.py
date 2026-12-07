import argparse
import json
import os
import time

import numpy as np
import torch

from train.train_dynamics import decode_frames, load_dynamics, load_tokenizer
from wm.data import TokenDataset, to_uint8


def keys_to_action(keys):
    left, right = "Left" in keys or "a" in keys, "Right" in keys or "d" in keys
    up = bool({"Up", "space", "w"} & keys)
    horiz = "LEFT" if left and not right else "RIGHT" if right and not left else ""
    if horiz and up:
        return f"{horiz}+UP"
    if horiz:
        return horiz
    return "UP" if up else "NOOP"


class WorldSession:
    def __init__(self, dyn, tok, data, context=4, steps=8, temperature=0.7, seed=0):
        self.dyn, self.tok, self.data = dyn, tok, data
        self.context, self.steps, self.temperature = context, steps, temperature
        self.max_ctx = dyn.max_frames - 1
        self.gen = torch.Generator(device=data.device).manual_seed(seed)
        self.reset()

    def reset(self, clip=None):
        if clip is None:
            clip = int(torch.randint(0, len(self.data), (1,), device=self.data.device, generator=self.gen))
        self.tokens = self.data.tokens[clip:clip + 1, :self.context].clone()
        self.actions = self.data.actions[clip:clip + 1, :self.context - 1].clone()
        return self.frame(-1)

    @torch.no_grad()
    def frame(self, index):
        return to_uint8(decode_frames(self.tok, self.tokens[:, index:index + 1 if index != -1 else None])[0, -1]).cpu().numpy()

    @torch.no_grad()
    def step(self, action):
        a = torch.tensor([[action]], dtype=self.actions.dtype, device=self.actions.device)
        self.actions = torch.cat([self.actions, a], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nxt = self.dyn.sample_next_frame(self.tokens, self.actions, self.steps, self.temperature, generator=self.gen)
        self.tokens = torch.cat([self.tokens, nxt[:, None]], dim=1)[:, -self.max_ctx:]
        self.actions = self.actions[:, -(self.max_ctx - 1):] if self.max_ctx > 1 else self.actions[:, :0]
        return self.frame(-1)


def load_session(args):
    device = "cuda"
    dyn, cfg, meta = load_dynamics(args.dynamics, device)
    tok = load_tokenizer(args.tokenizer, device)
    if not args.fp32:
        dyn, tok = dyn.to(torch.bfloat16), tok.to(torch.bfloat16)
    data = TokenDataset(args.tokens, cfg["frames"], "val", device=device)
    session = WorldSession(dyn, tok, data, args.context, args.steps, args.temperature, args.seed)
    map_path = args.action_map or os.path.join(args.tokens, "action_map.json")
    mapping = json.load(open(map_path))["map"] if os.path.exists(map_path) else {}
    return session, mapping


def benchmark(session, n):
    session.step(0)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(n):
        session.step(i % session.dyn.num_actions)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"{dt * 1000:.0f} ms/frame = {1 / dt:.1f} fps | MaskGIT steps {session.steps} | context {session.tokens.shape[1]} frames")


def run_gui(session, mapping, scale, fps_cap):
    import tkinter as tk

    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("CoinRun world model")
    label = tk.Label(root)
    label.pack()
    hud = tk.Label(root, font=("monospace", 10), justify="left", anchor="w")
    hud.pack(fill="x")
    state = {"keys": set(), "pending": {}, "code": None, "paused": False, "fps": 0.0, "img": None}

    def show(frame):
        img = Image.fromarray(frame).resize((frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST)
        state["img"] = ImageTk.PhotoImage(img)
        label.configure(image=state["img"])

    def on_press(e):
        k = e.keysym
        if k in state["pending"]:
            root.after_cancel(state["pending"].pop(k))
        if k in "12345678" and len(k) == 1:
            state["code"] = int(k) - 1
        elif k in ("r", "R"):
            show(session.reset())
        elif k in ("p", "P"):
            state["paused"] = not state["paused"]
        elif k in ("plus", "equal", "KP_Add"):
            session.temperature = round(min(2.0, session.temperature + 0.1), 2)
        elif k in ("minus", "KP_Subtract"):
            session.temperature = round(max(0.0, session.temperature - 0.1), 2)
        elif k == "bracketright":
            session.steps = min(16, session.steps + 1)
        elif k == "bracketleft":
            session.steps = max(1, session.steps - 1)
        elif k == "Escape":
            root.destroy()
        state["keys"].add(k)

    def on_release(e):
        k = e.keysym

        def release():
            state["pending"].pop(k, None)
            state["keys"].discard(k)
            if k in "12345678" and len(k) == 1:
                state["code"] = None

        state["pending"][k] = root.after(40, release)

    def tick():
        t0 = time.time()
        name = keys_to_action(state["keys"])
        code = state["code"] if state["code"] is not None else mapping.get(name, 0)
        if not state["paused"]:
            show(session.step(code))
            dt = time.time() - t0
            state["fps"] = 0.9 * state["fps"] + 0.1 / max(dt, 1e-6)
        src = f"code key {state['code'] + 1}" if state["code"] is not None else name
        hud.configure(text=f"action {src} -> latent {code} | {state['fps']:.1f} fps | temp {session.temperature} | "
                           f"steps {session.steps}{' | PAUSED' if state['paused'] else ''}\n"
                           f"arrows/space move+jump  1-8 raw codes  +/- temp  [ ] steps  r reset  p pause  esc quit")
        root.after(max(1, int(1000 / fps_cap - (time.time() - t0) * 1000)), tick)

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", on_release)
    show(session.frame(-1))
    root.after(100, tick)
    root.mainloop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamics", default="checkpoints/dynamics/last.pt")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer/last.pt")
    p.add_argument("--tokens", default="data/tokens")
    p.add_argument("--action-map", default=None)
    p.add_argument("--context", type=int, default=4)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()

    session, mapping = load_session(args)
    if args.benchmark:
        benchmark(session, args.benchmark)
        return
    if not mapping:
        print("no action_map.json found: arrow keys send latent 0; use keys 1-8 to pick codes")
    run_gui(session, mapping, args.scale, args.fps)


if __name__ == "__main__":
    main()
