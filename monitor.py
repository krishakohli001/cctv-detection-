#!/usr/bin/env python3
"""Safexpress CCTV monitor: loitering/intrusion + hazardous stacking + parcel damage
in ONE pipeline per camera stream.

Model A ("scene", segmentation): person, parcel, pallet, stack, forklift  -> tracked with ByteTrack
Model B ("damage", detection, optional): runs only on crops of tracked parcels
Rules (plain Python, no learning) turn tracks into alerts that a human must review.
The system reports EVENTS, never identities or intent.
"""
import argparse, datetime as dt, json, math, threading, time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely.geometry import Point, Polygon, box as sbox


# ----------------------------------------------------------------- helpers
def in_hours(t: dt.datetime, start: str, end: str) -> bool:
    s, e, now = dt.time.fromisoformat(start), dt.time.fromisoformat(end), t.time()
    return s <= now < e if s <= e else (now >= s or now < e)


class Persist:
    """A condition must hold for `hold` seconds; gaps shorter than `grace` are forgiven."""
    def __init__(self, grace=2.0):
        self.grace, self.first, self.last = grace, {}, {}

    def update(self, key, now) -> float:
        if key in self.last and now - self.last[key] > self.grace:
            self.first.pop(key, None)
        self.first.setdefault(key, now)
        self.last[key] = now
        return now - self.first[key]

    def prune(self, now):
        for k in [k for k, t in self.last.items() if now - t > self.grace]:
            self.first.pop(k, None)
            self.last.pop(k, None)


def height_m(base_y: float, px_h: float, calib) -> float:
    """calib = [[row_y1, px_per_metre1], [row_y2, px_per_metre2]] measured with a
    known-height pole at two floor rows. Linear interpolation/extrapolation."""
    (y1, s1), (y2, s2) = calib
    s = s1 + (base_y - y1) / (y2 - y1) * (s2 - s1)
    return px_h / max(s, 1e-6)


def lean_deg(poly):
    """Angle of the stack's vertical midline from image vertical (degrees)."""
    pts = np.asarray(poly, np.int32)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    if y1 - y0 < 20:
        return None
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(m, [pts - [x0, y0]], 1)
    ys, mids = [], []
    for r in range(int(0.15 * m.shape[0]), int(0.85 * m.shape[0]), 3):
        xs = np.flatnonzero(m[r])
        if len(xs) > 1:
            ys.append(r)
            mids.append((xs[0] + xs[-1]) / 2)
    if len(ys) < 5:
        return None
    return math.degrees(math.atan(np.polyfit(ys, mids, 1)[0]))


class Alerts:
    def __init__(self, out_dir, cooldown_s):
        self.dir, self.cooldown, self.sent = Path(out_dir), cooldown_s, {}
        (self.dir / "images").mkdir(parents=True, exist_ok=True)

    def emit(self, cam, rule, zone, detail, frame, key, now, boxes=()):
        k = (cam, rule, zone, key)
        if now - self.sent.get(k, -1e9) < self.cooldown:
            return
        self.sent[k] = now
        stamp = dt.datetime.now()
        stem = f"{stamp:%Y%m%d_%H%M%S}_{cam}_{rule}"
        img = frame.copy()
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.imwrite(str(self.dir / "images" / f"{stem}.jpg"), img)
        rec = dict(time=stamp.isoformat(timespec="seconds"), camera=cam, rule=rule,
                   zone=zone, track_id=int(key) if isinstance(key, (int, np.integer)) else str(key),
                   detail=detail, image=f"images/{stem}.jpg", status="needs_human_review")
        with open(self.dir / "alerts.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("ALERT", rec, flush=True)


class Grabber(threading.Thread):
    """Always holds the latest frame so slow inference never builds a video backlog."""
    def __init__(self, src):
        super().__init__(daemon=True)
        self.src, self.frame = src, None

    def run(self):
        cap = cv2.VideoCapture(self.src)
        while True:
            ok, f = cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(2)
                cap.release()
                cap = cv2.VideoCapture(self.src)


# ----------------------------------------------------------------- per-camera logic
class CameraMonitor:
    def __init__(self, cam, cfg, alerts, damage_model=None):
        self.cam, self.cfg, self.alerts, self.damage_model = cam, cfg, alerts, damage_model
        self.R = cfg["rules"]
        self.zones = [(z, Polygon(z["polygon"])) for z in cam.get("zones", [])]
        self.persist = Persist(self.R["grace_s"])
        self.votes = defaultdict(lambda: deque(maxlen=cfg["damage"]["window"]))
        self.last_check = {}
        self.role_of = {n: r for r, names in cfg["class_map"].items() for n in names}
        self.model = None  # one scene model instance PER camera (tracker state is per instance)

    # -- inference -----------------------------------------------------
    def infer(self, frame):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(self.cfg["models"]["scene"], task="segment")
        r = self.model.track(frame, persist=True, tracker=self.cfg["tracker"],
                             imgsz=self.cfg["imgsz"], conf=self.cfg["conf"],
                             device=self.cfg["device"], verbose=False)[0]
        dets = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            ids = (r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None
                   else -np.ones(len(cls), int))
            polys = r.masks.xy if r.masks is not None else [None] * len(cls)
            for b, c, i, p in zip(xyxy, cls, ids, polys):
                dets.append(dict(box=b, id=int(i), poly=p,
                                 role=self.role_of.get(r.names[c], "other")))
        return dets

    def process(self, frame, now):
        self.apply_rules(self.infer(frame), frame, now)

    def apply_rules(self, dets, frame, now):
        self.people_rules(dets, frame, now)
        self.stack_rules(dets, frame, now)
        self.damage_rules(dets, frame, now)
        self.persist.prune(now)

    # -- 1. loitering / intrusion ---------------------------------------
    def people_rules(self, dets, frame, now):
        wall = dt.datetime.now()
        for d in dets:
            if d["role"] != "person" or d["id"] < 0:
                continue
            x1, y1, x2, y2 = d["box"]
            foot = Point((x1 + x2) / 2, y2)
            for z, poly in self.zones:
                if z["type"] != "restricted" or not poly.contains(foot):
                    continue
                allowed = z.get("allowed_hours")
                if allowed is None or not in_hours(wall, *allowed):
                    if self.persist.update(("in", z["name"], d["id"]), now) >= self.R["min_presence_s"]:
                        self.alerts.emit(self.cam["id"], "restricted_zone_presence", z["name"],
                                         "person present outside permitted hours", frame, d["id"], now, [d["box"]])
                if z.get("dwell_seconds"):
                    dur = self.persist.update(("dw", z["name"], d["id"]), now)
                    if dur >= z["dwell_seconds"]:
                        self.alerts.emit(self.cam["id"], "excess_dwell", z["name"],
                                         f"stayed {dur:.0f}s (limit {z['dwell_seconds']}s)", frame, d["id"], now, [d["box"]])

    # -- 2. hazardous stacking -------------------------------------------
    def stack_rules(self, dets, frame, now):
        S, calib, cid = self.R["stack"], self.cam.get("height_calibration"), self.cam["id"]
        for d in dets:
            if d["role"] == "stack" and d["id"] >= 0 and d["poly"] is not None and len(d["poly"]) > 3:
                poly = np.asarray(d["poly"])
                if calib:
                    h = height_m(poly[:, 1].max(), poly[:, 1].max() - poly[:, 1].min(), calib)
                    if h > S["max_height_m"] and self.persist.update(("h", d["id"]), now) >= S["hold_s"]:
                        self.alerts.emit(cid, "excess_height", "-", f"est. {h:.2f} m > {S['max_height_m']} m",
                                         frame, d["id"], now, [d["box"]])
                ang = lean_deg(poly)
                if ang is not None and abs(ang) > S["max_lean_deg"] \
                        and self.persist.update(("l", d["id"]), now) >= S["hold_s"]:
                    self.alerts.emit(cid, "stack_lean", "-", f"est. lean {abs(ang):.1f} deg > {S['max_lean_deg']}",
                                     frame, d["id"], now, [d["box"]])
            if d["role"] in ("stack", "parcel", "pallet"):
                bb = sbox(*d["box"])
                for z, poly in self.zones:
                    if z["type"] == "clearance" and poly.intersects(bb) and \
                            poly.intersection(bb).area / max(bb.area, 1) > S["clearance_overlap"]:
                        if self.persist.update(("c", z["name"], d["id"]), now) >= S["hold_s"]:
                            self.alerts.emit(cid, "blocked_clearance", z["name"],
                                             "object inside aisle/exit clearance zone", frame, d["id"], now, [d["box"]])

    # -- 3. parcel damage (visible external damage only) ------------------
    def damage_rules(self, dets, frame, now):
        if self.damage_model is None:
            return
        D = self.cfg["damage"]
        for d in dets:
            if d["role"] != "parcel" or d["id"] < 0:
                continue
            x1, y1, x2, y2 = map(int, d["box"])
            if min(x2 - x1, y2 - y1) < D["min_box_px"] or now - self.last_check.get(d["id"], -1e9) < D["check_every_s"]:
                continue
            self.last_check[d["id"]] = now
            p = int(0.05 * max(x2 - x1, y2 - y1))
            crop = frame[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]
            res = self.damage_model.predict(crop, imgsz=D["imgsz"], conf=D["conf"],
                                            device=self.cfg["device"], verbose=False)[0]
            names = sorted({res.names[int(c)] for c in res.boxes.cls}) if len(res.boxes) else []
            self.votes[d["id"]].append(bool(names))
            if sum(self.votes[d["id"]]) >= D["votes_needed"]:
                self.alerts.emit(self.cam["id"], "parcel_damage", "-", f"visible damage: {names}",
                                 frame, d["id"], now, [d["box"]])


# ----------------------------------------------------------------- runners
def load_cfg(path):
    return yaml.safe_load(open(path))


def load_damage(cfg):
    p = cfg["models"].get("damage")
    if not p:
        return None
    from ultralytics import YOLO
    return YOLO(p, task="detect")


def run_live(cfg):
    alerts, dmg = Alerts(cfg["alerts_dir"], cfg["cooldown_s"]), load_damage(cfg)
    mons, grabs = [], []
    for cam in cfg["cameras"]:
        g = Grabber(cam["source"])
        g.start()
        mons.append(CameraMonitor(cam, cfg, alerts, dmg))
        grabs.append(g)
    period, nxt = 1.0 / cfg["target_fps"], [0.0] * len(mons)
    while True:
        busy = False
        for i, (m, g) in enumerate(zip(mons, grabs)):
            now = time.time()
            if g.frame is not None and now >= nxt[i]:
                nxt[i] = now + period
                m.process(g.frame.copy(), now)
                busy = True
        if not busy:
            time.sleep(0.005)


def run_file(cfg, path, cam_id):
    cam = next(c for c in cfg["cameras"] if c["id"] == cam_id)
    mon = CameraMonitor(cam, cfg, Alerts(cfg["alerts_dir"], cfg["cooldown_s"]), load_damage(cfg))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step, i = max(1, round(fps / cfg["target_fps"])), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            mon.process(frame, i / fps)  # simulated clock so dwell works on recordings
        i += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--video", help="test on a recorded file instead of live cameras")
    ap.add_argument("--camera", help="camera id (zones) to use with --video")
    a = ap.parse_args()
    c = load_cfg(a.config)
    run_file(c, a.video, a.camera or c["cameras"][0]["id"]) if a.video else run_live(c)
