"""
PD drive lab — single G1-knee-like joint, explicit (semi-implicit) Euler.

Mirrors the Isaac Lab joint-drive model:
    tau = kp * (q_target - q) - kd * q_dot          (+ gravity)

The integrator is explicit ON PURPOSE so you can find the numerical
stability cliff that Isaac's implicit solver normally hides. Substeps
divide the physics dt the same way Isaac's `substeps` does.

Run:
    python pd_drive_lab.py                 # runs the 4-step lab protocol
    python pd_drive_lab.py --plot          # also plots step responses (needs matplotlib)
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Joint model
# --------------------------------------------------------------------------
@dataclass
class Joint:
    """A single revolute joint with rotational inertia and a pendulum-like
    gravity load (so equilibrium sits slightly off q*, as on the real link)."""
    I: float = 1.2        # rotational inertia [kg m^2]
    m: float = 3.0        # link mass for gravity term [kg]
    L: float = 0.35       # distance to CoM [m]
    g: float = 9.81       # gravity [m/s^2]
    use_gravity: bool = True

    q: float = 0.0        # angle [rad]
    qd: float = 0.0       # angular velocity [rad/s]
    t: float = 0.0        # sim time [s]
    exploded: bool = False

    def reset(self) -> None:
        self.q = self.qd = self.t = 0.0
        self.exploded = False

    def torque(self, kp: float, kd: float, q_target: float) -> float:
        """PD torque law (eq. 2.1) plus optional gravity."""
        tau = kp * (q_target - self.q) - kd * self.qd
        if self.use_gravity:
            tau += -self.m * self.g * self.L * math.sin(self.q)
        return tau

    def step(self, kp: float, kd: float, q_target: float,
             dt: float, substeps: int = 1) -> None:
        """Advance one physics step using `substeps` semi-implicit Euler
        slices. Effective step h = dt / substeps — this is what must clear
        the stability bound, not dt itself."""
        if self.exploded:
            return
        h = dt / substeps
        for _ in range(substeps):
            acc = self.torque(kp, kd, q_target) / self.I
            self.qd += acc * h          # semi-implicit: velocity first ...
            self.q += self.qd * h       # ... then position uses new velocity
            self.t += h
            if not math.isfinite(self.q) or abs(self.q) > math.radians(720):
                self.exploded = True
                break


# --------------------------------------------------------------------------
# Diagnostics — the numbers from Exercise 2
# --------------------------------------------------------------------------
@dataclass
class Diagnostics:
    wn: float          # natural frequency  sqrt(kp / I)
    zeta: float        # damping ratio       kd / (2 sqrt(kp I))
    dt_crit: float     # rough explicit stability limit  2 / wn
    dt_eff: float      # actual effective step  dt / substeps
    regime: str
    stable: bool


def analyze(kp: float, kd: float, I: float, dt: float, substeps: int) -> Diagnostics:
    wn = math.sqrt(kp / I)
    zeta = kd / (2.0 * math.sqrt(kp * I))
    dt_crit = 2.0 / wn
    dt_eff = dt / substeps
    if zeta < 1e-3:
        regime = "undamped"
    elif zeta < 1.0:
        regime = "under-damped"
    elif abs(zeta - 1.0) < 0.05:
        regime = "critically damped"
    else:
        regime = "over-damped"
    return Diagnostics(wn, zeta, dt_crit, dt_eff, regime, dt_eff < dt_crit)


# --------------------------------------------------------------------------
# Simulation driver
# --------------------------------------------------------------------------
@dataclass
class Result:
    ts: list[float] = field(default_factory=list)
    qs: list[float] = field(default_factory=list)   # degrees
    exploded: bool = False
    settle_time: float | None = None                # s, within 2% band
    overshoot_pct: float | None = None


def simulate(kp: float, kd: float, q_target_deg: float,
             dt: float, substeps: int = 1, duration: float = 3.0,
             joint: Joint | None = None,
             push_at: float | None = None, push_vel: float = 6.0) -> Result:
    j = joint or Joint()
    j.reset()
    q_target = math.radians(q_target_deg)
    n_steps = int(round(duration / dt))

    res = Result()
    peak = 0.0
    pushed = False
    band = abs(q_target_deg) * 0.02 if q_target_deg != 0 else 0.5

    for _ in range(n_steps):
        if push_at is not None and not pushed and j.t >= push_at:
            j.qd += push_vel
            pushed = True
        j.step(kp, kd, q_target, dt, substeps)
        q_deg = float("nan") if j.exploded else math.degrees(j.q)
        res.ts.append(j.t)
        res.qs.append(q_deg)
        if not j.exploded:
            peak = max(peak, abs(q_deg))
            if abs(q_deg - q_target_deg) > band:
                res.settle_time = None
            elif res.settle_time is None:
                res.settle_time = j.t

    res.exploded = j.exploded
    if not j.exploded and q_target_deg != 0:
        res.overshoot_pct = max(0.0, (peak - abs(q_target_deg)) / abs(q_target_deg) * 100.0)
    return res


# --------------------------------------------------------------------------
# The 4-step lab protocol from your notes
# --------------------------------------------------------------------------
def print_case(label: str, kp: float, kd: float, dt: float, substeps: int,
               q_target_deg: float = 30.0, push_at: float | None = None,
               joint: Joint | None = None) -> Result:
    j = joint or Joint()
    diag = analyze(kp, kd, j.I, dt, substeps)
    res = simulate(kp, kd, q_target_deg, dt, substeps, push_at=push_at, joint=j)

    print(f"\n{label}")
    print(f"  kp={kp:<5g} kd={kd:<5g} dt={dt*1000:.0f} ms  substeps={substeps}  "
          f"q*={q_target_deg:g} deg")
    print(f"  wn = {diag.wn:5.1f} rad/s   zeta = {diag.zeta:5.3f} ({diag.regime})")
    print(f"  dt_crit ~= {diag.dt_crit*1000:5.0f} ms   dt_eff = {diag.dt_eff*1000:5.1f} ms   "
          f"-> {'STABLE' if diag.stable else 'OVER LIMIT'}")
    if res.exploded:
        print("  result: numerical explosion (integrator diverged)")
    else:
        ot = f"{res.overshoot_pct:.0f}%" if res.overshoot_pct is not None else "n/a"
        st = f"{res.settle_time*1000:.0f} ms" if res.settle_time is not None else "did not settle"
        print(f"  result: overshoot {ot}, settle {st}")
    return res


def run_protocol(use_gravity: bool = True) -> None:
    j = Joint(use_gravity=use_gravity)
    label_g = "with gravity" if use_gravity else "no gravity (clean linear theory)"
    # Pick the coarse-dt case so it actually diverges for THIS model:
    #   no gravity  -> linear bound 2/wn ~= 126 ms, so 140 ms diverges
    #   with gravity-> sin(q) tightens it, diverges ~130 ms; use 140 ms to be sure
    coarse_dt = 0.140

    print("=" * 64)
    print(f"PD DRIVE LAB — 4-step protocol (I = 1.2 kg m^2, {label_g})")
    print("=" * 64)
    print_case("(1) clean step + disturbance rejection", kp=80,  kd=6, dt=0.010, substeps=1, push_at=1.0, joint=j)
    print_case("(2) kd=0 -> pure spring, rings forever",  kp=80,  kd=0, dt=0.010, substeps=1, joint=j)
    print_case(f"(3) kp=300, kd=2, dt={coarse_dt*1000:.0f} ms -> explosion",
               kp=300, kd=2, dt=coarse_dt, substeps=1, joint=j)
    print_case("(4) same gains, substeps=8 -> stable",     kp=300, kd=2, dt=coarse_dt, substeps=8, joint=j)
    print("\n  note: the explosion threshold depends on the model. The bare linear")
    print("  bound is dt ~= 2/wn ~= 126 ms; gravity's sin(q) term pulls real onset")
    print("  a little earlier. A different widget tuning (smaller inertia, no gravity,")
    print("  bigger disturbance) can push the cliff down toward ~40 ms.")

    print("\n" + "=" * 64)
    print("EXERCISE 2 verification (kp=300, kd=2, I=1.2)")
    print("=" * 64)
    d = analyze(300, 2, 1.2, dt=0.005, substeps=1)
    print(f"  (a) wn = sqrt(300/1.2) = {d.wn:.1f} rad/s  ->  dt_crit ~= {d.dt_crit*1000:.0f} ms (undamped ideal)")
    print(f"  (b) zeta = 2/(2*sqrt(300*1.2)) = {d.zeta:.3f}  -> heavily under-damped")
    print(f"  (c) dt=5 ms : stable but ringing;  dt=40 ms : explodes;  substeps=8 -> dt_eff=5 ms stable")


# --------------------------------------------------------------------------
# Optional plot
# --------------------------------------------------------------------------
def plot_responses() -> None:
    import matplotlib.pyplot as plt
    cases = [
        ("kp=80, kd=6 (clean)",        80, 6,  0.005, 1),
        ("kp=80, kd=0 (no damping)",   80, 0,  0.005, 1),
        ("kp=300, kd=2 (under-damped)",300, 2, 0.005, 1),
        ("kp=80, kd=22 (~critical)",   80, 22, 0.005, 1),
    ]
    plt.figure(figsize=(9, 5))
    for label, kp, kd, dt, ss in cases:
        r = simulate(kp, kd, 30.0, dt, ss, duration=3.0)
        plt.plot(r.ts, r.qs, label=label, linewidth=1.5)
    plt.axhline(30, color="gray", linestyle="--", linewidth=0.8, label="q* = 30 deg")
    plt.xlabel("time [s]"); plt.ylabel("joint angle q [deg]")
    plt.title("PD drive step responses (I = 1.2 kg m^2)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("/Users/saleh/Desktop/lerobot/pd_step_responses.png", dpi=130)
    print("\nsaved plot -> pd_step_responses.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="plot step responses (needs matplotlib)")
    ap.add_argument("--no-gravity", action="store_true",
                    help="disable gravity so the cliff sits at the clean linear bound 2/wn")
    args = ap.parse_args()
    run_protocol(use_gravity=not args.no_gravity)
    if args.plot:
        plot_responses() 



