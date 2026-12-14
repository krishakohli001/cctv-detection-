import datetime as dt, sys, tempfile, numpy as np, cv2
sys.path.insert(0, ".")
import monitor as m

def test_helpers():
    assert m.in_hours(dt.datetime(2026,1,1,12), "06:00", "22:00")
    assert not m.in_hours(dt.datetime(2026,1,1,2), "06:00", "22:00")
    assert m.in_hours(dt.datetime(2026,1,1,2), "22:00", "06:00")   # crosses midnight
    assert abs(m.height_m(650, 240, [[400,120],[900,240]]) - 240/180) < 1e-6
    upright = [[100,0],[200,0],[200,400],[100,400]]
    assert abs(m.lean_deg(upright)) < 0.5
    tilted = [[140,0],[240,0],[160,400],[60,400]]  # midline shifts 80 px over 400 px = 11.3 deg
    assert 10 < abs(m.lean_deg(tilted)) < 12.5

def test_rules():
    cfg = m.load_cfg("config.yaml")
    cfg["cameras"][0]["zones"][0]["allowed_hours"] = None  # always restricted
    out = tempfile.mkdtemp()
    al = m.Alerts(out, 0)
    mon = m.CameraMonitor(cfg["cameras"][0], cfg, al)
    frame = np.zeros((1080,1920,3), np.uint8)
    person = dict(box=np.array([300,300,380,600.]), id=1, poly=None, role="person")   # foot inside cage1
    for t in range(0, 130):
        mon.apply_rules([person], frame, float(t))
    rules = [__import__("json").loads(l)["rule"] for l in open(out + "/alerts.jsonl")]
    assert "restricted_zone_presence" in rules and "excess_dwell" in rules
    # tall stack (px height 450 at base row 800 -> 450/ (120+ (400/500)*120=216) = 2.08 m)
    stack = dict(box=np.array([800,350,1000,800.]), id=7, role="stack",
                 poly=np.array([[800,350],[1000,350],[1000,800],[800,800]]))
    for t in range(200, 215):
        mon.apply_rules([stack], frame, float(t))
    rules = [__import__("json").loads(l)["rule"] for l in open(out + "/alerts.jsonl")]
    assert "excess_height" in rules and "blocked_clearance" in rules
    assert "stack_lean" not in rules

if __name__ == "__main__":
    test_helpers(); test_rules(); print("all tests passed")
