#!/usr/bin/env python3
"""
Automated Optical Tracking Sentry
---------------------------------
Webcam -> red object detection -> 3-D position (pinhole model) -> Kalman filter + online-learning
predictor (velocity & where the object WILL be) -> pan/tilt servo angles -> Arduino UNO (serial)
-> MG996R servos.  The laser fires only when the camera sees the target on the laser aim point.
Opens ONE window: webcam feed + a terminal. Type START in the terminal to begin tracking.

Run:
    pip install opencv-python numpy pyserial
    python sentry_tracker.py                 # webcam, auto-detect Arduino
    python sentry_tracker.py --cam 1         # pick another webcam
    python sentry_tracker.py --port COM5     # choose serial port
    python sentry_tracker.py --sim           # closed-loop simulation (no hardware)

Coordinate frame (fixed to the base, home pose = servos at 90/90):
    X = right, Y = up, Z = forward   (reported in cm, velocities in m/s)
"""
import argparse
import json
import math
import os
import re
import textwrap
import threading
import time
from collections import deque
try:
    import cv2
    import numpy as np
except ImportError as _e:
    raise SystemExit(
        f"\nMissing component: {_e.name}\n"
        "Install with:  pip install opencv-python numpy pyserial\n")

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # app still runs without pyserial (log-only mode)
    serial = None

# ============================ CONFIG ======================================
USE_LAPTOP_CAMERA = False # False = external webcam on the pan-tilt bracket (normal). True = laptop-camera test.
LAPTOP_CAM_INDEX = 0      # the built-in laptop camera is normally index 0
WEBCAM_INDEXES = (1, 2, 3)  # external USB webcam: index 0 is skipped so the laptop camera is never used by mistake
LAPTOP_HFOV_DEG = 70.0    # laptop cameras are usually wider than USB webcams
FRAME_W, FRAME_H = 640, 480

# --- camera / object model (CALIBRATE THESE) ---
FOCAL_PX = 600.0          # (legacy; focal is now auto-estimated or set with the Calibrate button)
OBJECT_DIAM_M = 0.04      # real diameter of the red object (4 cm pendulum bob)
MIN_RADIUS_PX = 5
CONFIG_FILE = "sentry_config.json"   # saved calibration (focal, colour, aim point)

# --- red colour thresholds (HSV, OpenCV H is 0..179) ---
RED_LO1, RED_HI1 = (0, 120, 70), (10, 255, 255)
RED_LO2, RED_HI2 = (170, 120, 70), (179, 255, 255)

# --- servo mapping ---
PAN_SIGN = -1             # default direction, matched to your rig. In the app: FLIP PAN reverses it
TILT_SIGN = -1            # default direction, matched to your rig. In the app: FLIP TILT reverses it
PAN_RANGE_DEG = 60        # pan servo travel used: 90 +/- 30 deg = 60..120 (the sketch enforces the same)
PAN_MIN, PAN_MAX = 90 - PAN_RANGE_DEG / 2, 90 + PAN_RANGE_DEG / 2
TILT_RANGE_DEG = 90       # tilt servo travel used: 90 +/- 45 deg = 45..135 (the sketch enforces the same)
TILT_MIN, TILT_MAX = 90 - TILT_RANGE_DEG / 2, 90 + TILT_RANGE_DEG / 2
MAX_SLEW_DPS = 150.0      # max servo speed in deg/s (frame-rate independent)

# --- tracking / prediction ---
LEAD_S = 0.12             # initial look-ahead (s); auto-tuned from the webcam's real FPS
SERVO_LAG_S = 0.08        # approx. MG996R response time added to the camera delay
HFOV_DEG = 60.0           # typical webcam horizontal field of view (used if not calibrated)
ACC_SD = 4.0              # Kalman process noise: expected acceleration (m/s^2)
MEAS_SD_XY = 0.01         # measurement noise (m)
MEAS_SD_Z = 0.05          # depth from blob size is noisier
LOST_TIMEOUT = 0.6        # s without detection before dropping the track
HOME_AFTER_S = 3.0        # object lost this long -> servos ease back to centre
HOME_SPEED_DPS = 45.0     # ...at this speed (deg/s)
MIN_LOCK_FRAMES = 10

# --- laser rule: fire only when the beam is verified ON the target ---
ALIGN_TOL_DEG = 2.0       # target must be within this angle of the laser aim point (TOL command changes it)
ALIGN_FRAMES = 2          # ...for this many consecutive camera frames (real servos jitter ~1 deg)
HOLD_S = 0.5              # once ON, the laser stays on through dropouts / wobble shorter than this
OFF_FACTOR = 3.0          # once ON, it only drops out if the error exceeds TOL x this (hysteresis)
LASER_REQUIRE_AIM = False  # False = laser ON whenever the red object is detected anywhere in view
BEAM_RELATIVE_AIM = True  # steer so the object lands on the laser aim point (not the image centre)
LASER_MAX_SPEED = None    # e.g. 2.0 to also require speed < 2 m/s; None = fire while moving too
LASER_AIM_PX = None       # pixel where the laser dot lands in the image; None = image centre

BAUD = 115200
# ==========================================================================


# ---------- geometry helpers ----------
def cam_to_world(p, pan_deg, tilt_deg):
    """Camera-frame vector -> base-fixed world frame. pan: right +, tilt: up +."""
    x, y, z = p
    t, a = math.radians(tilt_deg), math.radians(pan_deg)
    y1 = y * math.cos(t) + z * math.sin(t)
    z1 = -y * math.sin(t) + z * math.cos(t)
    x2 = x * math.cos(a) + z1 * math.sin(a)
    z2 = -x * math.sin(a) + z1 * math.cos(a)
    return np.array([x2, y1, z2])


def world_to_cam(w, pan_deg, tilt_deg):
    x, y, z = w
    a, t = math.radians(pan_deg), math.radians(tilt_deg)
    x1 = x * math.cos(a) - z * math.sin(a)
    z1 = x * math.sin(a) + z * math.cos(a)
    y2 = y * math.cos(t) - z1 * math.sin(t)
    z2 = y * math.sin(t) + z1 * math.cos(t)
    return np.array([x1, y2, z2])


def project(cam, f, cx, cy):
    """Camera-frame 3-D point -> pixel (u, v). Returns None if behind camera."""
    if cam[2] < 0.05:
        return None
    return cx + f * cam[0] / cam[2], cy - f * cam[1] / cam[2]


COLOR_RANGES = [(RED_LO1, RED_HI1), (RED_LO2, RED_HI2)]   # editable at runtime (click-to-learn)


def set_color_from_hsv(h, s, v):
    """Build detection thresholds around a clicked colour (handles hue wrap-around)."""
    smin, vmin = max(60, int(s) - 80), max(40, int(v) - 110)
    lo, hi = int(h) - 12, int(h) + 12
    if lo < 0:
        r = [((0, smin, vmin), (hi, 255, 255)), ((180 + lo, smin, vmin), (179, 255, 255))]
    elif hi > 179:
        r = [((lo, smin, vmin), (179, 255, 255)), ((0, smin, vmin), (hi - 180, 255, 255))]
    else:
        r = [((lo, smin, vmin), (hi, 255, 255))]
    COLOR_RANGES[:] = r


def _config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_FILE)


def load_config():
    try:
        with open(_config_path()) as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(d):
    try:
        with open(_config_path(), "w") as f:
            json.dump(d, f, indent=2)
    except Exception:
        pass


def detect_red(frame):
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, COLOR_RANGES[0][0], COLOR_RANGES[0][1])
    for lo, hi in COLOR_RANGES[1:]:
        mask |= cv2.inRange(hsv, lo, hi)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (u, v), r = cv2.minEnclosingCircle(c)
    if r < MIN_RADIUS_PX:
        return None
    return u, v, r


# ---------- 3-D constant-velocity Kalman filter ----------
class KF3D:
    def __init__(self):
        self.ready = False
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = np.diag([MEAS_SD_XY ** 2, MEAS_SD_XY ** 2, MEAS_SD_Z ** 2])
        self.frames = 0

    def reset(self):
        self.ready = False
        self.frames = 0

    def init(self, pos):
        self.x = np.concatenate([pos, np.zeros(3)])
        self.P = np.diag([0.01, 0.01, 0.05, 4.0, 4.0, 4.0])
        self.ready = True
        self.frames = 1

    def predict(self, dt):
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        q = ACC_SD ** 2
        Q = np.zeros((6, 6))
        for i in range(3):
            Q[i, i] = dt ** 4 / 4 * q
            Q[i, i + 3] = Q[i + 3, i] = dt ** 3 / 2 * q
            Q[i + 3, i + 3] = dt ** 2 * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R=None):
        R = self.R if R is None else R
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.frames += 1

    @property
    def pos(self):
        return self.x[:3]

    @property
    def vel(self):
        return self.x[3:]


class LaserGate:
    """Steady laser: turns ON after the object has been within ALIGN_TOL_DEG of the aim point for
    ALIGN_FRAMES frames; once ON it stays on through detection dropouts and wobble shorter than
    HOLD_S, and only drops out if the error stays above TOL x OFF_FACTOR. `reason` says why it is off."""

    def __init__(self):
        self.on, self.count, self.reason, self.last_good = False, 0, "idle", 0.0

    def reset(self, reason="idle"):
        self.on, self.count, self.reason = False, 0, reason

    def update(self, armed, locked, err_deg, speed, now=None):
        now = time.perf_counter() if now is None else now
        if not armed:
            self.reset("not armed")
            return False
        limit = ALIGN_TOL_DEG * (OFF_FACTOR if self.on else 1.0)
        speed_ok = LASER_MAX_SPEED is None or speed < LASER_MAX_SPEED
        good = bool(locked) and err_deg is not None and speed_ok and err_deg < limit
        if good:
            self.last_good = now
        if not good:                                   # why not?
            why = ("object not in view" if err_deg is None else "no lock yet" if not locked
                   else "moving too fast" if not speed_ok
                   else f"aiming: off by {err_deg:.1f} deg, need <{limit:g}")
        if not self.on:
            self.count = self.count + 1 if good else 0
            self.on = self.count >= ALIGN_FRAMES
            self.reason = "ON" if self.on else (why if not good else f"settling {self.count}/{ALIGN_FRAMES}")
        elif good:
            self.reason = "ON"
        elif now - self.last_good > HOLD_S:            # lost for longer than the hold time
            self.reset(why)
        else:
            self.reason = "ON (holding through a dropout)"
        return self.on


# ---------- self-learning motion predictor (online AI) ----------
class AIPredictor:
    """Learns the target's motion pattern while the sentry runs.
    A recursive-least-squares autoregressive model per axis: given the last few
    positions it predicts where the object will be LEAD_S seconds later. Unlike the
    constant-velocity Kalman prediction it learns curved / oscillating paths
    (e.g. a pendulum) so it doesn't lag at the turn-around points.
    It is only used once it has proven more accurate than the Kalman prediction."""
    TAPS, STEP, LAMBDA = 6, 0.04, 0.995

    def __init__(self, horizon):
        self.H = horizon
        n = self.TAPS + 1
        self.W = np.zeros((3, n))
        self.Pm = [np.eye(n) * 100.0 for _ in range(3)]
        self.buf = deque()
        self.n = 0
        self.e_ai = self.e_cv = 1.0       # running prediction errors (m)

    def clear(self):                      # keep what was learned, drop stale history
        self.buf.clear()

    def _arrays(self):
        ts = np.array([b[0] for b in self.buf])
        ps = np.array([b[1] for b in self.buf])
        vs = np.array([b[2] for b in self.buf])
        return ts, ps, vs

    def _feat(self, ts, ps, t_end):
        times = t_end - np.arange(self.TAPS) * self.STEP
        if times[-1] < ts[0]:
            return None
        return np.stack([np.interp(times, ts, ps[:, i]) for i in range(3)], axis=1)

    def push(self, t, pos, vel):
        """Feed a filtered measurement; learns from how well the past predicted it."""
        self.buf.append((t, pos, vel))
        while self.buf and t - self.buf[0][0] > 2.0:
            self.buf.popleft()
        ts, ps, vs = self._arrays()
        t_end = t - self.H
        f = self._feat(ts, ps, t_end)
        if f is None:
            return
        cv = np.array([np.interp(t_end, ts, ps[:, i]) + self.H * np.interp(t_end, ts, vs[:, i])
                       for i in range(3)])                 # constant-velocity baseline
        ai = np.zeros(3)
        for i in range(3):
            x = np.append(f[:, i], 1.0)
            ai[i] = self.W[i] @ x
            Px = self.Pm[i] @ x
            k = Px / (self.LAMBDA + x @ Px)
            self.W[i] += k * (pos[i] - ai[i])              # RLS weight update
            self.Pm[i] = (self.Pm[i] - np.outer(k, Px)) / self.LAMBDA
        self.n += 1
        self.e_ai += 0.05 * (np.linalg.norm(pos - ai) - self.e_ai)
        self.e_cv += 0.05 * (np.linalg.norm(pos - cv) - self.e_cv)

    @property
    def better(self):
        return self.n >= 60 and self.e_ai < 0.8 * self.e_cv

    def predict(self, t):
        if not self.buf:
            return None
        ts, ps, _ = self._arrays()
        f = self._feat(ts, ps, t)
        if f is None:
            return None
        return np.array([self.W[i] @ np.append(f[:, i], 1.0) for i in range(3)])


# ---------- closed-loop simulation of a swinging red bob ----------
class Sim:
    """Renders a pendulum in world space through the *current* pan/tilt camera,
    so the tracker really has to chase it."""
    L, THETA0, Z0 = 0.8, 0.9, 1.5

    def __init__(self, f, cx, cy):
        self.f, self.cx, self.cy = f, cx, cy
        self.t0 = time.time()
        self.w = math.sqrt(9.81 / self.L)
        self.marks = [np.array([x, y, 3.0]) for x in (-1.5, 0, 1.5) for y in (-0.5, 0.5, 1.5)]

    def world_pos(self, t):
        th = self.THETA0 * math.cos(self.w * t)
        return np.array([self.L * math.sin(th),
                         self.L * (1 - math.cos(th)) + 0.2,
                         self.Z0 + 0.15 * math.sin(0.7 * t)])

    def render(self, pan_geo, tilt_geo, offset=None, f=None, delay=0.0):
        """offset: camera position in world (None = at the pivot). Used for the fixed cam."""
        f = f or self.f
        off = np.zeros(3) if offset is None else offset
        frame = np.full((FRAME_H, FRAME_W, 3), 45, np.uint8)
        for m in self.marks:  # static blue reference dots show camera motion
            p = project(world_to_cam(m - off, pan_geo, tilt_geo), f, self.cx, self.cy)
            if p:
                cv2.circle(frame, (int(p[0]), int(p[1])), 6, (200, 140, 40), -1)
        w = self.world_pos(time.time() - self.t0 - delay)
        cam = world_to_cam(w - off, pan_geo, tilt_geo)
        p = project(cam, f, self.cx, self.cy)
        if p:
            r = int(f * OBJECT_DIAM_M / 2 / cam[2])
            cv2.circle(frame, (int(p[0]), int(p[1])), max(r, 1), (0, 0, 230), -1)
        return frame


# ---------- always-on serial link (own thread, 50 Hz, auto-reconnect) ----------
class SerialLink(threading.Thread):
    """Streams the latest command to the Arduino every 20 ms no matter what the
    camera loop is doing, and silently reconnects if the port drops."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.cmd = "900,900,0"
        self.ser = None
        self.ok = False
        self.status = "CONNECTING..."
        self.running = True
        self.last_rx = 0.0
        self.connected_at = 0.0
        self.got_ack = False
        self.paused = False
        self.last_line = ""
        self.rx_buf = b""
        self.attempt = 0
        self.port_name = ""

    def candidates(self):
        """Arduino-type ports only (genuine + CH340/FTDI/CP210x clones). If no port is labelled
        like that but exactly one non-Bluetooth port exists, use it."""
        keys = ("arduino", "ch340", "ch341", "wch", "usb serial", "usb-serial", "ftdi", "cp210",
                "silicon labs", "acm", "usbmodem", "usbserial")

        def score(p):
            d = (p.description + " " + (p.manufacturer or "") + " " + p.device).lower()
            return 9 if "bluetooth" in d else (0 if any(k in d for k in keys) else 1)

        ports = sorted(serial.tools.list_ports.comports(), key=score)
        best = [p.device for p in ports if score(p) == 0]
        others = [p.device for p in ports if score(p) == 1]
        return best or (others if len(others) == 1 else [])

    def drop(self, why):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser, self.ok, self.got_ack = None, False, False
        self.status = f"RECONNECTING ({why})"

    def run(self):
        if serial is None:
            self.status = "pyserial missing: pip install pyserial"
            return
        while self.running:
            if self.paused:                       # released for the Arduino IDE
                if self.ser:
                    try:
                        self.ser.close()
                    except Exception:
                        pass
                    self.ser = None
                self.ok, self.got_ack = False, False
                self.status = "RELEASED - port free for Arduino IDE"
                time.sleep(0.2)
                continue
            if self.ser is None:
                cands = [self.port] if self.port else self.candidates()
                if not cands:
                    self.status = "RECONNECTING (no Arduino found - plug in the USB cable)"
                    time.sleep(1.0)
                    continue
                port = cands[self.attempt % len(cands)]
                try:
                    self.ser = serial.Serial(port, BAUD, timeout=0, write_timeout=0.2)
                    self.status = f"BOOTING {port}..."
                    time.sleep(2.0)                       # UNO auto-resets on open
                    self.ser.reset_input_buffer()
                    self.connected_at = time.time()
                    self.port_name = port
                except Exception as e:
                    msg = str(e).lower()
                    self.attempt += 1                           # next time try the next port
                    busy = any(k in msg for k in ("denied", "busy", "permission", "in use"))
                    self.drop("port busy - close Serial Monitor/other app" if busy else str(e)[:30])
                    time.sleep(1.0)
                    continue
            try:
                self.ser.write((self.cmd + "\n").encode())
                data = self.ser.read(256)
                if data:
                    self.last_rx, self.got_ack = time.time(), True
                    self.rx_buf += data
                    while b"\n" in self.rx_buf:
                        line, self.rx_buf = self.rx_buf.split(b"\n", 1)
                        self.last_line = line.strip().decode(errors="ignore")
                    self.rx_buf = self.rx_buf[-200:]
                if self.got_ack and time.time() - self.last_rx > 1.5:
                    self.drop("no heartbeat")
                    continue
                self.ok = True
                self.status = f"OK  {self.port_name} @ {BAUD}"
                if not self.got_ack and time.time() - self.connected_at > 4.0:
                    self.status += " (no reply: upload the sketch?)"
            except Exception as e:
                self.drop("write failed")
                time.sleep(0.5)
                continue
            time.sleep(0.02)

    def stop(self):
        self.cmd = "900,900,0"
        time.sleep(0.1)
        self.running = False
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass


def open_camera(order):
    """Try the given camera indices in order, with several backends and with/without the
    low-latency settings. Returns (capture, index, first_frame) or (None, None, None)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for idx in order:
        for backend in backends:
            for fast in (True, False):
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    break                                   # this backend can't open it
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                if fast:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FPS, 60)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # always process the newest frame
                frame = None
                for _ in range(20):                         # cameras need a moment to start
                    ok, f = cap.read()
                    if ok and f is not None:
                        frame = f
                    elif frame is None:
                        time.sleep(0.05)
                if frame is not None:
                    return cap, idx, frame
                cap.release()
    return None, None, None


def screen_size():
    try:
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


# ---------- GUI app (drawn inside one OpenCV window) ----------
WIN = "Automated Optical Tracking Sentry"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREY, GREY_TXT, GREY_DIM = (166, 160, 154), (17, 17, 17), (64, 66, 60)        # BGR
C_OUT, C_SYS, C_ERR, C_CMD = (138, 252, 124), (79, 213, 255), (82, 82, 255), (255, 255, 255)


class App:
    def __init__(self, args):
        global FRAME_W, FRAME_H, OBJECT_DIAM_M, ALIGN_TOL_DEG
        self.args = args
        self.fixed_cam = bool(getattr(args, "fixed_cam", False))   # camera does NOT move with servos
        cfg = load_config()
        OBJECT_DIAM_M = cfg.get("diameter_m", OBJECT_DIAM_M)
        ALIGN_TOL_DEG = cfg.get("tol", ALIGN_TOL_DEG)
        if cfg.get("color_ranges"):
            COLOR_RANGES[:] = [(tuple(a), tuple(b)) for a, b in cfg["color_ranges"]]

        # ---- webcam state (connects now; keeps retrying if missing or unplugged) ----
        self.cfg = cfg
        self.pan_sign = cfg.get("pan_sign", PAN_SIGN)       # servo direction (saved by FLIP)
        self.tilt_sign = cfg.get("tilt_sign", TILT_SIGN)
        self.laser_aimed = bool(cfg.get("laser_aimed", LASER_REQUIRE_AIM))   # False: laser on whenever object seen
        self.mirror = bool(cfg.get("mirror", True))          # mirror view (like a selfie camera)
        self.limit_since, self.hint_t = None, -1e9
        if args.cam is not None:
            self.cam_order = [args.cam]
        elif self.fixed_cam:
            self.cam_order = [LAPTOP_CAM_INDEX] + [i for i in range(5) if i != LAPTOP_CAM_INDEX]
        else:
            self.cam_order = list(WEBCAM_INDEXES)
        self.cap = None
        self.cam_ok, self.cam_note = False, ""
        self.read_fail, self.loops = 0, 0
        self.last_cam_try = time.perf_counter()      # first automatic retry 3 s after start
        self.sim = None
        self.apply_camera_model()

        self.link = SerialLink(args.port)
        self.link.start()
        self.last_link_ok = None

        self.tracking = False
        self.laser_enabled = False
        self.quit = False
        self.lead = LEAD_S
        self.kf = KF3D()
        self.ai = AIPredictor(self.lead)
        self.gate = LaserGate()
        self.err_deg = None
        self.pred_name = "--"
        self.limit = ""
        self.pan_cmd, self.tilt_cmd = 90.0, 90.0
        self.pan_act, self.tilt_act = 90.0, 90.0       # estimated REAL servo pose
        self.pose_hist = deque(maxlen=400)             # (time, pan, tilt) history
        self.cam_delay = 0.05                          # webcam capture->PC delay (auto-tuned)
        self.laser = 0
        self.last_seen = 0.0
        self.last_t = self.t_start = time.perf_counter()
        self.nframes = 0
        self.last_log = 0.0
        self.fps = 0.0
        self.tx = ""
        self.calib = None
        self.fix = None                                # active FIX (laser-dot alignment) run
        self.laser_test_until = 0.0                    # LASER TEST: laser forced on until this time
        self.panel_data = (None, None, 0.0, False)
        self.typed = ""
        self.lines = []

        if args.sim:
            self.sim = Sim(self.f, self.cx, self.cy)
            self.cam_ok = True
        else:
            cap, idx, first = open_camera(self.cam_order)
            if cap is not None:
                self.camera_connected(cap, idx, first, announce=False)

        # ---- window layout (matches the sketch) ----
        # before START: feed = full width.  after START: feed = 75% width, grey panel = 25%.
        # The top area is sized so the 75% feed has the camera's true shape (no distortion).
        aspect = FRAME_H / FRAME_W
        sw, sh = screen_size()
        w = int(min(1000, sw * 0.95, 0.88 * sh / (0.75 * aspect + 0.25)))
        self.W = w
        self.top_h = int(0.75 * w * aspect)
        self.term_h = int(0.25 * w)
        self.H = self.top_h + self.term_h
        char_w = cv2.getTextSize("abcdefghij0123456789", FONT, 0.5, 1)[0][0] / 20.0
        self.max_chars = max(30, int(1.12 * (w - 20) / char_w))   # proportional font: avg char is narrower

        try:
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        except cv2.error:
            raise SystemExit(
                "\nYour OpenCV cannot open windows (it is the 'headless' build).\n"
                "Fix:  pip uninstall -y opencv-python-headless opencv-contrib-python-headless\n"
                "      pip install --force-reinstall opencv-python\n")
        self.log(f"Sentry ready | webcam {FRAME_W}x{FRAME_H} | focal {self.f:.0f}px ({self.f_src}) "
                 f"| ball dia {OBJECT_DIAM_M * 100:.1f} cm", C_SYS)
        if self.sim:
            self.log("SIMULATION mode (--sim): showing a swinging red ball instead of a webcam.", C_SYS)
        elif not self.cam_ok:
            self.log("WEBCAM NOT CONNECTED - retrying automatically every 3 s. Plug it in / close "
                     "Zoom, Teams, Camera app. (Looking at camera index "
                     + ", ".join(map(str, self.cam_order[:3])) + "; use --cam N to pick another.)", C_ERR)
        else:
            self.log(self.cam_note, C_SYS)
        if self.fixed_cam:
            self.log("TEST MODE: built-in laptop camera (fixed). Servos point toward the object as "
                     "the camera sees it; laser is disabled.", C_SYS)
        self.log(f"Mirror view {'ON' if self.mirror else 'OFF'} (type MIRROR OFF / ON to change).", C_SYS)
        self.log("Type START and press Enter to begin tracking.  (HELP for all commands)", C_SYS)

    @property
    def eff_pan(self):
        """Pan direction as seen in the (possibly mirrored) picture: mirroring flips left/right,
        so the servo direction is flipped with it and the servo still turns the correct way."""
        return -self.pan_sign if self.mirror else self.pan_sign

    # ----- webcam handling -----
    def apply_camera_model(self):
        """Camera centre, focal length and laser aim point from the frame size / saved calibration."""
        self.cx, self.cy = FRAME_W / 2, FRAME_H / 2
        cfg, args = self.cfg, self.args
        same = (cfg.get("frame") == [FRAME_W, FRAME_H]
                and bool(cfg.get("fixed", False)) == self.fixed_cam)
        hfov = LAPTOP_HFOV_DEG if self.fixed_cam else HFOV_DEG
        f_est = (FRAME_W / 2) / math.tan(math.radians(hfov) / 2)
        if args.focal:
            self.f, self.f_src = args.focal, "command line"
        elif same and cfg.get("focal"):
            self.f, self.f_src = cfg["focal"], "saved calibration"
        else:
            self.f, self.f_src = f_est, f"estimate (HFOV {hfov:.0f} deg)"
        if same and cfg.get("aim"):
            ax, ay = cfg["aim"]
            self.aim = (FRAME_W - ax if self.mirror else ax, ay)
        else:
            self.aim = LASER_AIM_PX or (self.cx, self.cy)

    def camera_connected(self, cap, idx, frame, announce=True):
        global FRAME_W, FRAME_H
        self.cap, self.cam_ok, self.read_fail = cap, True, 0
        FRAME_H, FRAME_W = frame.shape[:2]
        self.apply_camera_model()
        self.cam_note = f"Webcam connected: camera index {idx} ({FRAME_W}x{FRAME_H})"
        self.nframes = 0
        self.t_start = time.perf_counter()
        self.kf.reset()
        self.ai.clear()
        if announce:
            self.log(self.cam_note, C_SYS)

    def read_camera(self, now):
        """Next webcam frame, or None while the webcam is missing (reconnects by itself)."""
        if self.cap is not None:
            ok, f = self.cap.read()
            if ok and f is not None:
                self.read_fail = 0
                return f
            self.read_fail += 1
            if self.read_fail > 20:                     # unplugged / taken over by another app
                self.cap.release()
                self.cap, self.cam_ok = None, False
                self.log("WEBCAM DISCONNECTED - retrying automatically...", C_ERR)
            return None
        if now - self.last_cam_try > 3.0:
            self.last_cam_try = now
            cap, idx, first = open_camera(self.cam_order[:3])
            if cap is not None:
                self.camera_connected(cap, idx, first)
                return first
        return None

    # ----- serial -----
    def send(self, pan, tilt, laser):
        self.tx = f"{int(round(pan * 10))},{int(round(tilt * 10))},{int(laser)}"   # tenths of a degree
        self.link.cmd = self.tx          # the link thread streams this continuously

    # ----- terminal -----
    def log(self, msg, color=C_OUT):
        text = f"[{time.strftime('%H:%M:%S')}] {msg}"
        for line in textwrap.wrap(text, self.max_chars, subsequent_indent="    ", break_long_words=True):
            self.lines.append((line, color))
        del self.lines[:-200]

    def on_key(self, k):
        if k in (13, 10):
            text, self.typed = self.typed.strip(), ""
            if text:
                self.log("> " + text, C_CMD)
                self.run_command(text)
        elif k in (8, 127):
            self.typed = self.typed[:-1]
        elif k == 27:
            self.typed = ""
        elif 32 <= k < 127 and len(self.typed) < 60:
            self.typed += chr(k)

    def run_command(self, text):
        parts = text.upper().replace(",", " ").split()
        c = parts[0]
        if parts[:2] == ["90", "90"] or c in ("CENTER", "CENTRE"):
            self.cmd_center()
        elif c == "MIRROR":
            self.cmd_mirror(parts[1] if len(parts) > 1 else "")
        elif c in ("FIX", "ALIGN"):
            self.cmd_fix()
        elif c == "START":
            self.start_tracking()
        elif c == "STOP":
            self.stop_tracking()
        elif c in ("EXIT", "QUIT"):
            self.quit = True
        elif c == "LASER" and len(parts) > 1 and parts[1] == "TEST":
            self.laser_test_until = time.perf_counter() + 2.0
            self.log("LASER TEST: laser ON for 2 s, no tracking needed. Keep eyes away from the beam. "
                     "No dot? -> wiring (laser on pin D8).", C_SYS)
        elif c == "TOL" and len(parts) > 1:
            self.cmd_tol(parts[1])
        elif c == "LASER" and len(parts) > 1 and parts[1] in ("ANY", "ALWAYS", "AIMED"):
            self.laser_aimed = parts[1] == "AIMED"
            self.gate.reset()
            self.save()
            self.log("Laser mode: " + ("AIMED - only when the object is on the crosshair" if self.laser_aimed
                                        else "ANY - ON whenever the red object is detected anywhere in view") + " (saved)", C_SYS)
        elif c == "LASER" and len(parts) > 1 and parts[1] in ("ON", "OFF"):
            if parts[1] == "ON" and self.fixed_cam:
                self.log("Laser is disabled in laptop-camera test mode (camera can't verify the aim).", C_ERR)
                return
            self.laser_enabled = parts[1] == "ON"
            self.log("Laser ARMED - fires only when aligned on target" if self.laser_enabled
                     else "Laser DISABLED", C_SYS)
        elif c == "FLIP" and len(parts) > 1 and parts[1] in ("PAN", "TILT"):
            self.cmd_flip(parts[1])
        elif c == "BALL" and len(parts) > 1:
            self.cmd_ball(parts[1])
        elif c == "CAL" and len(parts) > 1:
            self.cmd_cal(parts[1])
        elif c in ("HELP", "?"):
            for line in ("START          begin tracking (laser auto-armed unless laptop-camera test)",
                         "MIRROR ON|OFF  mirror the webcam view (servos stay correct either way)",
                         "FIX            auto-align laser with camera (flashes laser at a wall ~2 s)",
                         "90 90          hold both servos at exactly 90 deg (to set the bracket straight)",
                         "STOP           stop, servos back to centre, laser off",
                         "LASER TEST     fire the laser for 2 s (checks wiring, no tracking needed)",
                         "LASER ON|OFF   arm / disable the laser",
                         "LASER ANY      laser ON whenever the red object is seen (default)",
                         "LASER AIMED    laser ON only when the object is on the crosshair",
                         "TOL <deg>      how close to the aim point before it fires (default 2.0)",
                         "FLIP PAN|TILT  reverse a servo's direction (if it moves away from the object)",
                         "BALL <cm>      diameter of your red ball (default 4.0)",
                         "CAL <cm>       hold ball <cm> from the webcam, still -> auto-calibrate",
                         "EXIT           close the app"):
                self.log(line, C_SYS)
        else:
            self.log("Unknown command. Type HELP.", C_ERR)

    def start_tracking(self):
        if self.tracking:
            self.log("Already tracking.", C_SYS)
            return
        self.kf.reset()
        self.ai.clear()
        self.gate.reset()
        self.fix = None
        self.tracking = True
        self.laser_enabled = not self.fixed_cam
        self.log("TRACKING STARTED - finding the red object, converting position to servo angles, "
                 "sending to Arduino.", C_SYS)
        if self.fixed_cam:
            self.log("Laser stays OFF in laptop-camera test mode.", C_SYS)
        else:
            self.log("Laser armed: ON whenever the red object is detected in view "
                     "(LASER AIMED = only on the crosshair, LASER OFF = disable).", C_SYS)

    def stop_tracking(self):
        if not self.tracking:
            self.log("Not tracking. Type START.", C_SYS)
            return
        self.tracking = False
        self.laser_enabled = False
        self.laser = 0
        self.pan_cmd = self.tilt_cmd = 90.0
        self.kf.reset()
        self.ai.clear()
        self.gate.reset()
        self.log("TRACKING STOPPED - servos returning to centre, laser off.", C_SYS)

    # ----- optional tuning commands -----
    def save(self):
        self.cfg = {"frame": [FRAME_W, FRAME_H], "fixed": self.fixed_cam, "focal": self.f,
                    "diameter_m": OBJECT_DIAM_M,
                    "color_ranges": [[list(a), list(b)] for a, b in COLOR_RANGES],
                    "aim": [FRAME_W - self.aim[0] if self.mirror else self.aim[0], self.aim[1]],
                    "pan_sign": self.pan_sign, "tilt_sign": self.tilt_sign, "mirror": self.mirror,
                    "tol": ALIGN_TOL_DEG, "laser_aimed": self.laser_aimed}
        save_config(self.cfg)

    def cmd_tol(self, arg):
        global ALIGN_TOL_DEG
        try:
            v = float(arg)
            if not 0.2 <= v <= 10:
                raise ValueError
        except ValueError:
            self.log("Usage: TOL 2.0   (degrees, between 0.2 and 10)", C_ERR)
            return
        ALIGN_TOL_DEG = v
        self.gate.reset()
        self.save()
        self.log(f"Laser fires when the object is within {v:g} deg of the aim point (saved).", C_SYS)

    def cmd_mirror(self, arg):
        new = {"ON": True, "OFF": False}.get(arg, not self.mirror)
        if new != self.mirror:
            self.mirror = new
            self.aim = (FRAME_W - self.aim[0], self.aim[1])      # keep the aim point on the same real spot
            self.pose_hist.clear()
            self.kf.reset()
            self.ai.clear()
            self.gate.reset()
            self.save()
        self.log(f"Mirror view {'ON' if self.mirror else 'OFF'} (saved). Servo direction is compensated "
                 f"automatically.", C_SYS)

    def cmd_fix(self):
        """Auto-align: flash the laser for ~2 s, find the dot in the camera image, make that
        pixel the laser aim point (the laser and webcam are separate, so they never match exactly)."""
        if self.fixed_cam:
            self.log("FIX needs the pan-tilt webcam: the laser is disabled in laptop-camera test mode.", C_ERR)
            return
        if not self.cam_ok or self.cap is None and not self.sim:
            self.log("FIX needs the webcam connected.", C_ERR)
            return
        self.tracking = False
        self.laser_enabled = False
        self.laser = 0
        self.fix = {"t0": time.perf_counter(), "off": [], "on": []}
        self.log("FIX: aim the sentry at a wall or sheet of paper 1-2 m away (same distance as your "
                 "target). The laser will flash for ~2 s. Keep eyes and mirrors away from the beam.", C_SYS)

    def run_fix(self, frame, now):
        """Returns the laser flag for this frame; finishes by setting self.aim."""
        f = self.fix
        t = now - f["t0"]
        gray = frame.astype(np.float32).sum(axis=2)
        if t < 0.8:
            f["off"].append(gray)                       # laser off: reference pictures
            return 0
        if t < 2.2:
            if t > 1.2:                                 # laser on: ignore the first 0.4 s (camera delay)
                f["on"].append(gray)
            return 1
        self.fix = None
        if len(f["off"]) < 3 or len(f["on"]) < 3:
            self.log("FIX failed: webcam too slow / no frames. Try again.", C_ERR)
            return 0
        diff = cv2.GaussianBlur(np.clip(np.mean(f["on"], 0) - np.mean(f["off"], 0), 0, None), (9, 9), 0)
        peak = float(diff.max())
        if peak < 60:
            self.log("FIX failed: no laser dot seen. Aim at a pale wall/paper, dim the room a little, "
                     "and check the laser is wired to D8.", C_ERR)
            return 0
        m = cv2.moments((diff > 0.5 * peak).astype(np.uint8), binaryImage=True)
        x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        dx, dy = x - self.cx, y - self.cy
        self.aim = (x, y)
        self.gate.reset()
        self.save()
        ah = math.degrees(math.atan(dx / self.f))
        av = math.degrees(math.atan(-dy / self.f))
        self.log(f"FIX done: laser dot at pixel ({x:.0f}, {y:.0f}) = {abs(ah):.1f} deg {'right' if ah >= 0 else 'left'}, "
                 f"{abs(av):.1f} deg {'up' if av >= 0 else 'down'} of the image centre. "
                 f"Aim point updated & saved. Type START.", C_SYS)
        return 0

    def cmd_center(self):
        """Alignment mode: tracking paused, both servos held at exactly 90 deg, laser off."""
        was = self.tracking
        self.fix = None
        self.tracking = False
        self.laser_enabled = False
        self.laser = 0
        self.pan_cmd = self.tilt_cmd = self.pan_act = self.tilt_act = 90.0
        self.pose_hist.clear()
        self.kf.reset()
        self.ai.clear()
        self.gate.reset()
        self.send(90.0, 90.0, 0)
        self.log("Servos held at PAN 90 / TILT 90 (laser off). Set the bracket straight now."
                 + (" Tracking paused." if was else "") + " Type START to resume.", C_SYS)

    def cmd_flip(self, which):
        if which == "PAN":
            self.pan_sign = -self.pan_sign
        else:
            self.tilt_sign = -self.tilt_sign
        self.pose_hist.clear()                           # old poses used the old direction
        self.pan_cmd = self.tilt_cmd = self.pan_act = self.tilt_act = 90.0   # re-centre so the object is findable
        self.kf.reset()
        self.ai.clear()
        self.gate.reset()
        self.save()
        self.log(f"{which} direction reversed (saved). Pan sign {self.pan_sign:+d}, tilt sign {self.tilt_sign:+d}.", C_SYS)

    def cmd_ball(self, arg):
        global OBJECT_DIAM_M
        try:
            cm = float(arg)
            if cm <= 0:
                raise ValueError
        except ValueError:
            self.log("Usage: BALL 4.0   (diameter in cm)", C_ERR)
            return
        OBJECT_DIAM_M = cm / 100
        self.kf.reset()
        self.save()
        self.log(f"Ball diameter set to {cm:.1f} cm (saved)", C_SYS)

    def cmd_cal(self, arg):
        try:
            dist = float(arg)
            if dist <= 0:
                raise ValueError
        except ValueError:
            self.log("Usage: CAL 50   (distance from webcam to ball in cm)", C_ERR)
            return
        if not self.tracking:
            self.log("Type START first, then CAL.", C_ERR)
            return
        self.calib = {"Z": dist / 100, "D": OBJECT_DIAM_M, "rs": []}
        self.log(f"Calibrating: keep the ball still {dist:.0f} cm from the webcam...", C_SYS)

    def collect_calibration(self, det):
        c = self.calib
        if not c or not det:
            return
        c["rs"].append(det[2])
        if len(c["rs"]) >= 25:
            r_px = float(np.median(c["rs"]))
            self.f = 2 * r_px * c["Z"] / c["D"]            # pinhole: d_px = f * D / Z
            self.f_src = "your calibration"
            self.calib = None
            self.kf.reset()
            self.ai.clear()
            self.save()
            self.log(f"Calibrated: focal length {self.f:.0f}px (saved)", C_SYS)

    # ----- camera/servo timing -----
    def pose_at(self, t):
        """Estimated servo pose (pan, tilt in degrees from centre) at time t."""
        h = self.pose_hist
        if len(h) < 2 or t <= h[0][0]:
            return h[0][1], h[0][2]
        ts = [x[0] for x in h]
        return (float(np.interp(t, ts, [x[1] for x in h])),
                float(np.interp(t, ts, [x[2] for x in h])))

    def tune_latency(self, now):
        """Measure the webcam's real frame rate and set camera delay / look-ahead to match."""
        fps = self.nframes / (now - self.t_start)
        self.cam_delay = 2.0 / fps                        # ~2 frames capture->PC pipeline
        self.lead = 3.0 / fps + SERVO_LAG_S              # + processing/serial + servo lag
        self.ai = AIPredictor(self.lead)
        self.log(f"Auto-tune: webcam {fps:.1f} FPS -> camera delay {self.cam_delay * 1000:.0f} ms, "
                 f"prediction look-ahead {self.lead * 1000:.0f} ms", C_SYS)

    def check_link(self):
        ok = self.link.ok
        if ok != self.last_link_ok:
            self.log("ARDUINO " + self.link.status, C_SYS if ok else C_ERR)
            self.last_link_ok = ok

    # ----- main loop -----
    def run(self):
        while not self.quit:
            if not self.step():
                time.sleep(0.03)
            k = cv2.waitKey(1)
            if k != -1:
                self.on_key(k & 0xFF)
            self.loops += 1
            if self.loops > 15 and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        self.close()

    def step(self):
        now = time.perf_counter()                       # microsecond-resolution clock
        dt = min(max(now - self.last_t, 1e-4), 0.1)
        self.last_t = now
        self.fps = 0.9 * self.fps + 0.1 / dt
        # estimate where the servos REALLY point (first-order lag behind the commands)
        k = 1.0 - math.exp(-dt / SERVO_LAG_S)
        self.pan_act += (self.pan_cmd - self.pan_act) * k
        self.tilt_act += (self.tilt_cmd - self.tilt_act) * k
        self.pose_hist.append((now, self.eff_pan * (self.pan_act - 90), self.tilt_sign * (self.tilt_act - 90)))
        pan_now, tilt_now = self.pose_hist[-1][1], self.pose_hist[-1][2]
        pan_geo, tilt_geo = self.pose_at(now - self.cam_delay)   # pose when this frame was captured
        if self.fixed_cam:                              # laptop camera never moves with the servos
            pan_geo = tilt_geo = pan_now = tilt_now = 0.0

        if self.sim:
            # the simulated camera turns like a real rig: undo the mirror-world sign to get the physical pan
            frame = self.sim.render(pan_geo * self.pan_sign * self.eff_pan, tilt_geo, delay=self.cam_delay)
        else:
            frame = self.read_camera(now)
        if frame is not None and self.mirror:
            frame = cv2.flip(frame, 1)                  # mirror view

        self.check_link()
        if frame is None:                               # webcam not connected
            self.fix = None
            self.laser = 0
            self.gate.reset()
            self.kf.reset()
            self.panel_data = (None, None, 0.0, False)
            self.send(self.pan_cmd, self.tilt_cmd, int(now < self.laser_test_until))   # keep streaming angles
            self.render(None)
            return False
        self.nframes += 1
        if self.nframes == 90:
            self.tune_latency(now)
        if not self.tracking:                           # preview only: just the webcam feed
            laser = (self.run_fix(frame, now) if self.fix else 0) or int(now < self.laser_test_until)
            self.send(self.pan_cmd, self.tilt_cmd, laser)           # keep the Arduino link alive
            self.render(frame)
            return True

        det = detect_red(frame)
        self.collect_calibration(det)
        if det:
            u, v, r = det
            z = self.f * OBJECT_DIAM_M / (2 * r)         # depth from apparent size
            if BEAM_RELATIVE_AIM:                        # measure from the laser aim point, not the lens axis
                u, v = u - (self.aim[0] - self.cx), v - (self.aim[1] - self.cy)
            cam = np.array([(u - self.cx) * z / self.f, (self.cy - v) * z / self.f, z])
            w = cam_to_world(cam, pan_geo, tilt_geo)
            if not self.kf.ready:
                self.kf.init(w)
            else:
                self.kf.predict(dt)
                self.kf.update(w)
            self.last_seen = now
            self.ai.push(now, self.kf.pos.copy(), self.kf.vel.copy())
        elif self.kf.ready and now - self.last_seen < LOST_TIMEOUT:
            self.kf.predict(dt)                          # coast on prediction while briefly hidden
        else:
            self.kf.reset()
            self.ai.clear()

        locked = self.kf.ready and self.kf.frames >= MIN_LOCK_FRAMES and det is not None
        pred_px, pos, vel, speed = None, None, None, 0.0
        if self.kf.ready:
            pos, vel = self.kf.pos, self.kf.vel
            speed = float(np.linalg.norm(vel))
            target = pos + vel * self.lead                # Kalman: where it WILL be
            ai_t = self.ai.predict(now)
            use_ai = (ai_t is not None and self.ai.better
                      and np.linalg.norm(ai_t - target) < 0.5)   # sanity guard
            if use_ai:
                target = ai_t
            self.pred_name = "AI" if use_ai else "KF"
            pan_t = math.degrees(math.atan2(target[0], target[2]))
            tilt_t = math.degrees(math.atan2(target[1], math.hypot(target[0], target[2])))
            pan_raw, tilt_raw = 90 + self.eff_pan * pan_t, 90 + self.tilt_sign * tilt_t
            pan_goal = float(np.clip(pan_raw, PAN_MIN, PAN_MAX))       # servo can never be asked
            tilt_goal = float(np.clip(tilt_raw, TILT_MIN, TILT_MAX))   # for more than its range
            self.limit = " ".join(n for n, hit in (("PAN-LIMIT", pan_raw != pan_goal),
                                                   ("TILT-LIMIT", tilt_raw != tilt_goal)) if hit)
            if self.limit:                                # stuck at an end stop for a while?
                if self.limit_since is None:
                    self.limit_since = now
                elif now - self.limit_since > 2.0 and now - self.hint_t > 20.0:
                    self.hint_t = now
                    self.log("Servo is stuck at its end stop. If it moves AWAY from the object, "
                             "type FLIP PAN or FLIP TILT.", C_SYS)
            else:
                self.limit_since = None
            slew = MAX_SLEW_DPS * dt                      # frame-rate independent speed limit
            self.pan_cmd += float(np.clip(pan_goal - self.pan_cmd, -slew, slew))
            self.tilt_cmd += float(np.clip(tilt_goal - self.tilt_cmd, -slew, slew))
            pred_px = project(world_to_cam(target, pan_now, tilt_now), self.f, self.cx, self.cy)
            if pred_px and BEAM_RELATIVE_AIM:            # draw the predicted spot back in picture coordinates
                pred_px = (pred_px[0] + self.aim[0] - self.cx, pred_px[1] + self.aim[1] - self.cy)

            # laser rule: fire only when the camera SEES the target on the laser aim point
            self.err_deg = None
            if det:
                self.err_deg = math.degrees(math.hypot(
                    math.atan((det[0] - self.aim[0]) / self.f),
                    math.atan((det[1] - self.aim[1]) / self.f)))
            if self.laser_aimed:                          # only when the object is on the crosshair
                g_locked, g_err = locked, self.err_deg
            else:                                         # whenever the object is detected anywhere in view
                g_locked, g_err = det is not None, (0.0 if det is not None else None)
            self.laser = int(self.gate.update(self.laser_enabled, g_locked, g_err, speed))
        else:
            self.pred_name = "--"
            self.limit = ""
            self.limit_since = None
            if now - self.last_seen > HOME_AFTER_S:      # target lost for a while: ease back to centre
                hs = HOME_SPEED_DPS * dt
                self.pan_cmd += float(np.clip(90 - self.pan_cmd, -hs, hs))
                self.tilt_cmd += float(np.clip(90 - self.tilt_cmd, -hs, hs))
            self.err_deg = None
            self.gate.reset("no target")
            self.laser = 0

        self.send(self.pan_cmd, self.tilt_cmd, self.laser or int(now < self.laser_test_until))   # always streaming

        self.draw_overlay(frame, det, pred_px)
        self.panel_data = (pos, vel, speed, locked)
        self.render(frame)

        if now - self.last_log > 0.1 and pos is not None:
            self.last_log = now
            e = "--" if self.err_deg is None else format(self.err_deg, ".2f")
            self.log(f"X{pos[0]*100:+6.1f} Y{pos[1]*100:+6.1f} Z{pos[2]*100:5.1f}cm "
                     f"V{speed:4.2f}m/s -> PAN {self.pan_cmd:5.1f} TILT {self.tilt_cmd:5.1f} deg | "
                     f"LASER {'ON' if self.laser else 'off [' + self.gate.reason + ']'} | TX {self.tx}"
                     + (" | ARD " + m.group(0) if (m := re.search(r"laser=\d", self.link.last_line or "")) else "")
                     + (f" | {self.limit}: object beyond servo range" if self.limit else ""))
        return True

    # ----- drawing -----
    def draw_overlay(self, frame, det, pred_px):
        ax, ay = int(self.aim[0]), int(self.aim[1])        # laser aim point
        cv2.line(frame, (ax - 15, ay), (ax + 15, ay), (255, 255, 0), 1)
        cv2.line(frame, (ax, ay - 15), (ax, ay + 15), (255, 255, 0), 1)
        if det:
            u, v, r = det
            col = (0, 0, 255) if self.laser else (0, 255, 0)
            cv2.circle(frame, (int(u), int(v)), int(r), col, 2)
            cv2.circle(frame, (int(u), int(v)), 3, col, -1)
            if pred_px:
                pu, pv = int(pred_px[0]), int(pred_px[1])
                cv2.line(frame, (int(u), int(v)), (pu, pv), (0, 200, 255), 1)
                cv2.drawMarker(frame, (pu, pv), (0, 200, 255), cv2.MARKER_CROSS, 18, 2)

    def text(self, img, s, x, y, color, scale=0.5, thick=1):
        cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)

    def render(self, frame):
        W, TOP, H = self.W, self.top_h, self.H
        canvas = np.zeros((H, W, 3), np.uint8)
        vw = int(W * 0.75) if self.tracking else W
        if frame is None:
            canvas[0:TOP, 0:vw] = (22, 22, 22)
            msg, sub = "WEBCAM NOT CONNECTED", "Plug it in or close other apps using it - reconnecting automatically"
            tw = cv2.getTextSize(msg, FONT, 1.0, 2)[0][0]
            self.text(canvas, msg, max(10, (vw - tw) // 2), TOP // 2, (80, 80, 255), 1.0, 2)
            sw_ = cv2.getTextSize(sub, FONT, 0.5, 1)[0][0]
            self.text(canvas, sub, max(10, (vw - sw_) // 2), TOP // 2 + 32, (200, 200, 200), 0.5, 1)
        else:
            canvas[0:TOP, 0:vw] = cv2.resize(frame, (vw, TOP))
        ok = self.link.ok                               # Arduino link status, always visible
        label = "ARDUINO " + self.link.status[:46]
        cv2.rectangle(canvas, (0, 0), (cv2.getTextSize(label, FONT, 0.5, 1)[0][0] + 34, 26), (0, 0, 0), -1)
        cv2.circle(canvas, (13, 13), 5, (80, 220, 80) if ok else (60, 60, 255), -1)
        self.text(canvas, label, 24, 18, (80, 220, 80) if ok else (90, 90, 255), 0.5, 1)
        if self.tracking:
            self.draw_panel(canvas, vw, W, TOP)
        # black terminal below both
        cv2.line(canvas, (0, TOP), (W, TOP), (60, 60, 60), 1)
        lh, inp = 19, 30
        n = (self.term_h - inp - 8) // lh
        for i, (txt, col) in enumerate(self.lines[-n:]):
            self.text(canvas, txt, 10, TOP + 8 + (i + 1) * lh - 4, col, 0.5)
        cv2.line(canvas, (0, H - inp), (W, H - inp), (60, 60, 60), 1)
        cur = "_" if int(time.time() * 2) % 2 == 0 else " "
        self.text(canvas, "> " + self.typed + cur, 10, H - 9, (255, 255, 255), 0.6)
        cv2.imshow(WIN, canvas)

    def draw_panel(self, canvas, x0, x1, h):
        canvas[0:h, x0:x1] = GREY
        pos, vel, speed, locked = self.panel_data
        pw = x1 - x0
        s = max(0.45, min(0.75, pw / 340.0))               # text scales with panel width
        step = min(int(34 * s / 0.55), int((h - 30) / 13.8))   # rows always fit the panel height
        x, y = x0 + 14, 14 + step
        status = "SEARCHING..." if pos is None else ("LOCKED" if locked else "ACQUIRING")
        self.text(canvas, status, x, y, GREY_TXT, s + 0.1, 2)
        y += int(step * 1.4)
        self.text(canvas, "POSITION", x, y, GREY_DIM, s * 0.8, 1)
        for lab, i in (("X", 0), ("Y", 1), ("Z", 2)):
            y += step
            val = "---" if pos is None else f"{pos[i] * 100:7.1f} cm"
            self.text(canvas, f"{lab}: {val}", x, y, GREY_TXT, s, 2)
        y += int(step * 1.4)
        self.text(canvas, "VELOCITY", x, y, GREY_DIM, s * 0.8, 1)
        for lab, i in (("Vx", 0), ("Vy", 1), ("Vz", 2)):
            y += step
            val = "---" if vel is None else f"{vel[i]:6.2f} m/s"
            self.text(canvas, f"{lab}: {val}", x, y, GREY_TXT, s, 2)
        y += step
        self.text(canvas, "|V|: " + ("---" if vel is None else f"{speed:6.2f} m/s"), x, y, GREY_TXT, s, 2)
        y = h - 14 - step
        self.text(canvas, "LASER: " + ("ON" if self.laser else "off"), x, y, GREY_TXT, s * 0.9, 2)
        ok = self.link.ok
        self.text(canvas, "Arduino " + ("OK" if ok else "reconnecting"), x, y + int(step * 0.8),
                  (30, 100, 20) if ok else (40, 30, 170), s * 0.8, 2)

    def close(self):
        try:
            self.link.stop()
            if self.cap:
                self.cap.release()
        finally:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="serial port (normally auto-detected)")
    ap.add_argument("--cam", type=int, default=None, help="camera index (0, 1, 2...)")
    ap.add_argument("--webcam", action="store_true", help="use the pan-tilt webcam (default)")
    ap.add_argument("--laptop", action="store_true", help="TEST MODE: use the built-in laptop camera (fixed, laser off)")
    ap.add_argument("--focal", type=float, default=None, help="override focal length in pixels")
    ap.add_argument("--sim", action="store_true", help="simulated pendulum, no webcam needed")
    args = ap.parse_args()
    args.fixed_cam = (args.laptop or USE_LAPTOP_CAMERA) and not args.webcam and not args.sim
    try:
        App(args).run()
    except SystemExit:
        raise
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print(tb)
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sentry_error.log"), "w") as fh:
                fh.write(tb)
        except Exception:
            pass
        input("Press Enter to close...")


if __name__ == "__main__":
    main()
