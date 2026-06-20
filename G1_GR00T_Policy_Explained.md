# GR00T Locomotion Policy — Visual Study Guide

> Prep notes for working with the Unitree G1 at ELM.
> Deployment code: `src/lerobot/robots/unitree_g1/gr00t_locomotion.py`
> Algorithm **confirmed from NVIDIA primary sources** (see §10).

---

## TL;DR (confirmed)

```
  ┌──────────────────────────────────────────────────────────────────┐
  │  ALGORITHM   :  PPO  (Proximal Policy Optimization, Schulman 2017) │ ✅ confirmed
  │  FRAMEWORK   :  NVIDIA Isaac Lab (v2.3.2)                          │ ✅ confirmed
  │  MODEL       :  Decoupled WBC  (lower body = RL, upper body = IK)  │ ✅ confirmed
  │  STYLE       :  asymmetric actor-critic + history estimator        │ ✅ per model card
  │  WHAT LEROBOT DOES:  only RUNS the frozen .onnx (no training code) │ ✅ verified in repo
  └──────────────────────────────────────────────────────────────────┘
```

**In one sentence:** a tiny (470K-param) PPO-trained network reads the last 120 ms of sensors +
your joystick, and 50×/sec outputs 15 small nudges to the leg & waist joints to stay balanced
and walk.

---

## 0. ⚠️ Two different GR00T policies — don't mix them up

This is the #1 thing that will confuse you at ELM. The repo `NVlabs/GR00T-WholeBodyControl`
contains **two generations** of policy:

```
   ┌────────────────────────────┐        ┌────────────────────────────┐
   │   DECOUPLED WBC  (older)    │        │   SONIC  (newer, 2025)      │
   │   ◀── lerobot runs THIS     │        │   arXiv:2511.07820          │
   ├────────────────────────────┤        ├────────────────────────────┤
   │ lower body  = RL locomotion │        │ ONE unified policy          │
   │ upper body  = IK / interp   │        │ (motion tracking task)      │
   │ asymmetric actor-critic     │        │ SYMMETRIC actor-critic      │
   │ estimator + actor split     │        │ motion encoders + decoders  │
   │ 6 PAST frames (history)     │        │ 10 FUTURE frames (mocap)    │
   │ action = 15D (legs+waist)   │        │ action = 29D (all joints)   │
   │ small MLPs (~470K params)   │        │ big MLPs [2048..512], 1-42M │
   │ NO teacher-student          │        │ NO teacher-student          │
   │                             │        │ (aux motion-decoder loss)   │
   └────────────────────────────┘        └────────────────────────────┘
            ▲                                       ▲
   Balance.onnx + Walk.onnx              not used by lerobot (yet)
   from nepyope/GR00T-WholeBodyControl_g1

   BOTH are trained with PPO in Isaac Lab. Everything below = the DECOUPLED WBC.
```

---

## 1. The big picture (one glance)

```
   YOU (joystick)                    THE ROBOT (sensors)
        │                                   │
        │ vx, vy, turn,                     │ IMU + 29 joint
        │ height                            │ angles & speeds
        ▼                                   ▼
   ╔═══════════════════════════════════════════════════╗
   ║           BUILD ONE 86D "FRAME"                    ║   gr00t_locomotion.py:167-175
   ║      commands + state + last action                ║
   ╚═══════════════════════════════════════════════════╝
        │
        ▼  keep the last 6 frames  (= 120 ms of history)
   ╔═══════════════════════════════════════════════════╗
   ║              516D STACKED INPUT                    ║   deque(maxlen=6) :178-184
   ╚═══════════════════════════════════════════════════╝
        │
        ▼  ONE onnx call  (all 470K params live in here)
   ╔═══════════════════════════════════════════════════╗
   ║        NEURAL NET   estimator ──► actor            ║   :192-194
   ╚═══════════════════════════════════════════════════╝
        │
        ▼  15 numbers
   ╔═══════════════════════════════════════════════════╗
   ║    target_pos = standing_pose + action × 0.25      ║   :197
   ╚═══════════════════════════════════════════════════╝
        │
        ▼  per-joint PD control  →  motor torque
   LEGS + WAIST MOVE       (arms handled separately by IK/teleop)
```

---

## 2. The input — what the robot "feels" (86 numbers / frame)

```
 ╔═══════════════════════════ 86D FRAME ═══════════════════════════╗
 ║                                                                  ║
 ║  [0:3]   velocity command   vx, vy, yaw_rate   ┐                 ║
 ║  [3]     height command                        │ WHAT YOU        ║ ◀─ the ONLY
 ║  [4:7]   orientation command (lean)            ┘ WANT (7D)       ║    part you
 ║ ───────────────────────────────────────────────────────────────║    control
 ║  [7:10]  angular velocity (IMU: am I spinning?) ┐                ║
 ║  [10:13] gravity vector     (IMU: where's down?)│ HOW I'M        ║
 ║  [13:42] joint positions    (29 joints)         │ DOING (64D)    ║
 ║  [42:71] joint velocities   (29 joints)         ┘                ║
 ║ ───────────────────────────────────────────────────────────────║
 ║  [71:86] previous action    (15D, fed back)       MEMORY (15D)   ║ ◀─ smooths motion
 ║                                                                  ║
 ╚══════════════════════════════════════════════════════════════════╝
```

### Scaling — why every channel × a constant (`:163-165`)

```
   RAW SENSORS                          NORMALIZED for the net
   joint speed ~15 rad/s    ── ×0.05 ──►  ~0.75       ┐
   gyro        ~4 rad/s     ── ×0.25 ──►  ~1.0        │ all roughly
   gravity      0.9         ── ×1.0  ──►  0.9         │ in -1..1
   command      1.0         ──×[2,2,0.25]►  ~2.0      ┘

   joint angle :  (q − standing_pose) × 1.0   ◀─ measured RELATIVE to standing pose
                                                  so "0" = neutral stance
```

> ⚠️ **These scales are PART of the trained model.** Mismatch them → robot still "runs" but
> balances subtly wrong. Top sim-to-real bug. (Pasted ref doc says `ang_vel=0.5`; **code says 0.25
> — trust the code.**)

---

## 3. Why 6 frames? PHOTO vs FILM

```
   ONE FRAME = a PHOTO 📷            SIX FRAMES = a SHORT FILM 🎞️
   ┌───────────┐                    ┌───┬───┬───┬───┬───┬───┐
   │  robot    │                    │t-5│t-4│t-3│t-2│t-1│ t │  ◀─ newest = right
   │ mid-stride│                    └───┴───┴───┴───┴───┴───┘
   └───────────┘                      oldest            now
   Falling? Recovering?             From the CHANGE between frames the net
   IMPOSSIBLE to tell.              INFERS velocity, foot contacts, floor
                                    slipperiness — info the sensors never
                                    measure directly.

   6 frames × 86D = 516D            at 50 Hz  →  last 120 ms

   sliding window:   push newest ──►[t-5 t-4 t-3 t-2 t-1 t]──► drop oldest
                     (deque maxlen=6; pre-filled with ZEROS on reset →
                      first ~6 ticks run on blank history → looks twitchy)
```

---

## 4. The two-part brain — ESTIMATOR → ACTOR (the clever bit)

```
                         516D history (6 frames)
                                  │
                                  ▼
                    ╔══════════════════════════╗
                    ║       ESTIMATOR          ║   Linear 516→256→256→35
                    ║     "the guesser"        ║   ELU activations
                    ║  guess the HIDDEN physics║   ~207K params
                    ║  I can't measure         ║
                    ╚══════════════════════════╝
                                  │
                                  ▼  35D belief state
                          ┌───────┴────────┐
                       [0:3]            [3:35]
                       raw              L2-NORMALIZED
                       (3D)             (32D)  ──► length forced to 1
                       e.g. est.        only DIRECTION means anything
                       base velocity    (stops it drifting → stability)
                          │                 │
                          └────────┬────────┘
                                   │  +  most-recent 86D frame
                                   ▼
                    ╔══════════════════════════╗
                    ║         ACTOR            ║   Linear 121→512→256→256→15
                    ║      "the decider"       ║   ELU activations
                    ║  situation + understanding║   ~263K params
                    ║  → what should legs do?  ║
                    ╚══════════════════════════╝
                                   │
                                   ▼
                       15D action (6 L-leg + 6 R-leg + 3 waist)
```

### Why split it? The training-time cheat (= "asymmetric")

```
   ┌─────────────── IN SIMULATION ───────────────┐   ┌──── ON REAL ROBOT ────┐
   │  computer KNOWS everything:                  │   │  only noisy IMU +     │
   │   • true friction                            │   │  joint sensors.       │
   │   • contact forces        "privileged info"  │   │  privileged info GONE │
   │   • exact base velocity                      │   │                       │
   └──────────────────────────────────────────────┘   └───────────────────────┘
                       │                                          ▲
       CRITIC uses privileged info (training only)                │
       ACTOR/ESTIMATOR must GUESS it from                 estimator reconstructs
       120 ms of proprioception history  ─────────────────────────┘

   "asymmetric actor-critic" = critic sees more than the actor during training.
   At DEPLOY time the critic is thrown away; only estimator+actor ship in the .onnx.
```

---

## 5. The output — gentle nudges, not raw commands (`:197`)

```
   network 15 outputs are NOT "knee = 47°".  They are small DELTAS:

      target_pos  =  standing_pose      +     action      ×   0.25
                     ▲                        ▲                ▲
                     known-good crouch        net's nudge      ACTION_SCALE
                     (knees 0.3,              (−1..1-ish)      keeps it small
                      hips −0.1,                                & safe
                      ankles −0.2)

   ── RESIDUAL POLICY ──  start from a posture you KNOW is stable, let the net
                          make only tiny corrections. Big reason it transfers
                          sim→real without faceplanting.
```

### These are TARGET ANGLES, not torques — the control chain:

```
   ┌──────────┐   target   ┌──────────────┐  torque  ┌────────┐   ┌───────┐
   │ NEURAL   │   angle q  │ PD CONTROLLER │  τ       │ MOTOR  │   │ JOINT │
   │ NET      │ ─────────► │ kp·(q−qₐ)     │ ───────► │        │──►│ MOVES │
   │ (onnx)   │            │  − kd·q̇       │          └────────┘   └───────┘
   └──────────┘            └──────────────┘
                            ▲ the kp/kd gains from your earlier question
```

The **arms (14 DOF) are NOT touched** by this policy → that's what lets the G1
**walk and manipulate at the same time**.

---

## 6. Two policies, one switch (`:186-189`)

```
                joystick command magnitude  |cmd|
                            │
              ┌─────────────┴──────────────┐
        |cmd| < 0.05                   |cmd| ≥ 0.05
        (barely moving)                (pushing stick)
              │                             │
              ▼                             ▼
        ┌───────────┐                 ┌───────────┐
        │ BALANCE   │                 │   WALK    │   two separate .onnx files,
        │  .onnx    │                 │   .onnx   │   same architecture,
        │ stand/    │                 │ locomotion│   different training objective
        │ recover   │                 │           │
        └───────────┘                 └───────────┘

        simple HARD switch — not a blended command-conditioned policy.
```

---

## 7. The full loop in plain English (`run_step`, :121-205)

```
  1. no sensor data?           →  return {}                         :131
  2. read joystick             →  cmd = [fwd, side, turn]           :142-145
                                  buttons R1/R2 raise/lower height
  3. read 29 joints + IMU       from lowstate                       :148-160
  4. scale + build 86D frame                                        :163-175
  5. push to 6-deep history, flatten → 516D                         :178-184
  6. pick brain: |cmd|<0.05 ? balance : walk                        :186-189
  7. run onnx  →  15 numbers                                        :192-194
  8. target = standing_pose + action×0.25                           :197
  9. package {"left_hip_pitch.q": …, …}                             :200-205
```

---

## 8. Where this sits in the whole G1 stack

```
        ╔════════════════ unitree_g1.py ════════════════╗
        ║                                                ║
   teleop/exo ──► arm targets (14 joints) ──┐            ║
        ║                                    │           ║
   _controller_loop @50Hz ──► GR00T ──► leg+waist (15) ─┤           ║
        ║         (THIS FILE)                │           ║
        ║                                    ▼           ║
        ║                          publish_lowcmd @250Hz ║
        ║                          applies kp/kd PD per  ║
        ║                          joint → q,qd,kp,kd,tau║
        ╚════════════════════════════════│═══════════════╝
                                          ▼
                              Unitree SDK  →  motors
   (sim: loopback DDS + MuJoCo   |   real: ZMQ shim → run_g1_server.py)
```

---

## 9. Constants cheat-sheet (from the actual code)

```
ACTION_SCALE   = 0.25          control_dt    = 0.02  (50 Hz)
ANG_VEL_SCALE  = 0.25          DOF_POS_SCALE = 1.0
DOF_VEL_SCALE  = 0.05          CMD_SCALE     = [2.0, 2.0, 0.25]
height_cmd default = 0.74 m    history       = 6 frames (120 ms)
obs = 86D/frame → 516D stacked     action = 15D (legs 12 + waist 3)
arms = 14 DOF, NOT controlled here
policy switch: |cmd| < 0.05 → balance, else walk

GROOT_DEFAULT_ANGLES (the "crouch"): hip_pitch −0.1, knee 0.3, ankle_pitch −0.2, rest 0
```

---

## 10. ✅ Confirmed sources (verified June 2026)

| Claim | Confirmed? | Source |
|---|---|---|
| Trained with **PPO** | ✅ | SONIC paper: *"We train the policy using proximal policy optimization (PPO) (Schulman et al., 2017)"* |
| Framework = **Isaac Lab** v2.3.2 | ✅ | NVlabs/GR00T-WholeBodyControl README + training scripts |
| lerobot runs **Decoupled WBC** (RL lower + IK upper) | ✅ | DeepWiki `G1DecoupledWholeBodyPolicy`; repo desc "Decoupled WBC models" |
| **asymmetric actor-critic** + estimator(516→35) + actor(121→15) | ✅ | `nepyope/GR00T-WholeBodyControl_g1` model card |
| 6-frame (516D) history, 15D leg+waist action, residual ×0.25 | ✅ | model card + `gr00t_locomotion.py` |
| lerobot has **no training code** — inference only | ✅ | `gr00t_locomotion.py` = one `policy.run(onnx)` call |
| ~~teacher-student / RMA~~ | ❌ corrected | model card says **asymmetric actor-critic**, not distillation |
| SONIC (newer) = symmetric, 29D, 10 future frames | ✅ (≠ deployed) | arXiv:2511.07820 — a DIFFERENT model, not run by lerobot |

**Links**
- Repo: https://github.com/NVlabs/GR00T-WholeBodyControl
- SONIC paper (PPO confirmed): https://arxiv.org/abs/2511.07820
- Deployed weights + model card: https://huggingface.co/nepyope/GR00T-WholeBodyControl_g1
- DeepWiki (Decoupled WBC): https://deepwiki.com/NVlabs/GR00T-WholeBodyControl/1.2-key-features

### One-liner for ELM
> *"It's a PPO-trained (Isaac Lab) Decoupled-WBC locomotion policy — asymmetric actor-critic with a
> history estimator that infers hidden dynamics; lerobot just runs the frozen ONNX through a PD
> controller. The arms are decoupled (IK/teleop), which is what lets it walk and manipulate at once."*

### Why this matters at ELM
- **PPO is on-policy → a SIM algorithm.** You train in Isaac Lab and *deploy* frozen weights (what
  lerobot does). "RL fine-tuning on the real G1" would be a different, much harder thing.
- The hard part isn't the RL — it's the **sim-to-real gap**: domain randomization in training, and
  matching deployment obs/scaling/PD gains *exactly* to what the policy trained on. That glue is
  `gr00t_locomotion.py`, and that's where debugging time goes.

---

*Source: `src/lerobot/robots/unitree_g1/gr00t_locomotion.py` · NVIDIA GR00T Whole-Body Control (Isaac Lab, PPO).*
