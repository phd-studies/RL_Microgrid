"""
microgrid_dashboard.py  –  Manim Community Edition
72-Hour Microgrid Performance Dashboard  (3-Column Cinematic Layout)

Three vertical columns (PPO │ SAC │ DDPG) run in parallel, each showing:
  • Top half   – Animated single-line microgrid diagram with glowing flows
  • Bottom half – Real-time Battery SOC graph with 0.15 / 0.98 safety bounds
  • Footer     – Running "Net Cost" counter ($ ticker)

A shared digital clock at the top ticks  Day 1-3 × Hour 00-23.
DDPG constraint violations flash the column border red.
Baseline (no-storage, non-DRL) cost is shown as a reference.

Usage
-----
    manim -pqh microgrid_dashboard.py MicrogridDashboard
"""

# =====================================================================
# 1. IMPORTS & SETUP
# =====================================================================
from manim import *
import numpy as np
import torch
from stable_baselines3 import SAC, PPO
from microgrid_training import MicrogridEnv, DDPG

# =====================================================================
# 2. LOAD PRETRAINED MODELS
# =====================================================================
print("Loading pretrained models …")

model_sac = SAC.load("sac_microgrid_controller")
model_ppo = PPO.load("ppo_microgrid_controller")

_env_tmp   = MicrogridEnv()
state_dim  = _env_tmp.observation_space.shape[0]   # 6
action_dim = _env_tmp.action_space.shape[0]         # 5
agent_ddpg = DDPG(state_dim, action_dim)
agent_ddpg.actor.load_state_dict(
    torch.load("ddpg_actor_weights.pth", map_location="cpu")
)
agent_ddpg.actor.eval()
del _env_tmp

print("All models loaded.")

# =====================================================================
# 3. PRE-COMPUTE 72-HOUR SIMULATION DATA
# =====================================================================
HOURS      = 72                     # 3 × 24-h days
BASE_SEEDS = [100, 200, 300]        # one seed per day


def simulate_72h(policy_fn, label="agent"):
    """Run 3 chained 24-h episodes, keeping SOC continuous.

    Returns
    -------
    socs, cum_costs, p_ess, p_dg (N×4), p_grid, c_pen — all length-72.
    """
    env = MicrogridEnv()

    socs       = np.zeros(HOURS, dtype=np.float32)
    cum_costs  = np.zeros(HOURS, dtype=np.float32)
    p_ess_arr  = np.zeros(HOURS, dtype=np.float32)
    p_dg_arr   = np.zeros((HOURS, 4), dtype=np.float32)
    p_grid_arr = np.zeros(HOURS, dtype=np.float32)
    c_pen_arr  = np.zeros(HOURS, dtype=np.float32)

    running_cost = 0.0
    carry_soc    = 0.3          # initial SOC on day-1

    for day_idx, seed in enumerate(BASE_SEEDS):
        obs, _ = env.reset(seed=seed)
        env.soc = carry_soc     # preserve SOC across days

        for step in range(24):
            hour = day_idx * 24 + step
            socs[hour] = env.soc

            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)

            step_cost = info["c_dg_total"] + info["c_grid"] + info["c_pen"]
            running_cost    += step_cost
            cum_costs[hour]  = running_cost

            p_ess_arr[hour]  = info["p_ess"]
            p_dg_arr[hour]   = info["p_dg"]
            p_grid_arr[hour] = info["p_grid"]
            c_pen_arr[hour]  = info["c_pen"]

        carry_soc = env.soc

    return socs, cum_costs, p_ess_arr, p_dg_arr, p_grid_arr, c_pen_arr


# ── policy wrappers ─────────────────────────────────────────────────
def sac_policy(obs):
    action, _ = model_sac.predict(obs, deterministic=True)
    return action

def ppo_policy(obs):
    action, _ = model_ppo.predict(obs, deterministic=True)
    return action

def ddpg_policy(obs):
    with torch.no_grad():
        return agent_ddpg.select_action(obs)

def baseline_policy(obs):
    """No-storage baseline: DGs at mid-range, ESS idle."""
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


print("Simulating 72-hour traces …")

soc_ppo,  cost_ppo,  ess_ppo,  dg_ppo,  grid_ppo,  pen_ppo  = simulate_72h(ppo_policy,  "PPO")
soc_sac,  cost_sac,  ess_sac,  dg_sac,  grid_sac,  pen_sac  = simulate_72h(sac_policy,  "SAC")
soc_ddpg, cost_ddpg, ess_ddpg, dg_ddpg, grid_ddpg, pen_ddpg = simulate_72h(ddpg_policy, "DDPG")
soc_base, cost_base, ess_base, dg_base, grid_base, pen_base  = simulate_72h(baseline_policy, "Baseline")

print("Simulation complete.")


# =====================================================================
# 4. MANIM SCENE
# =====================================================================
class MicrogridDashboard(Scene):
    def construct(self):
        # ── layout constants ────────────────────────────────────
        CX     = [-4.7, 0.0, 4.7]          # column centre-x
        CW     = 4.3                        # column width
        NAMES  = ["PPO", "SAC", "DDPG"]
        COLORS = ["#FFD700", "#00E676", "#FF5252"]   # gold, green, red

        soc_arrays  = [soc_ppo,  soc_sac,  soc_ddpg]
        cost_arrays = [cost_ppo, cost_sac, cost_ddpg]
        ess_arrays  = [ess_ppo,  ess_sac,  ess_ddpg]
        dg_arrays   = [dg_ppo,   dg_sac,   dg_ddpg]
        grid_arrays = [grid_ppo, grid_sac, grid_ddpg]

        ht = ValueTracker(0)        # master "hour" knob

        # ── digital clock ───────────────────────────────────────
        clock = always_redraw(lambda: Text(
            "Day {}  \u00b7  {:02d}:00".format(
                int(np.clip(ht.get_value(), 0, 71)) // 24 + 1,
                int(np.clip(ht.get_value(), 0, 71)) % 24),
            font_size=36, weight=BOLD, font="Courier New",
        ).move_to([0, 3.65, 0]))

        subtitle = Text(
            "72-Hour Microgrid RL Comparison",
            font_size=14, color=GREY_A,
        ).move_to([0, 3.30, 0])

        # ── helpers ─────────────────────────────────────────────
        def _rect_icon(label, x, y, fc, sc, w=0.48, h=0.26, fs=9):
            """Small rounded-rectangle icon with centred label."""
            r = RoundedRectangle(width=w, height=h, corner_radius=0.04,
                                 fill_color=fc, fill_opacity=0.60,
                                 stroke_color=sc, stroke_width=1.2)
            t = Text(label, font_size=fs, color=WHITE, weight=BOLD)
            return VGroup(r, t).move_to([x, y, 0])

        def _circ_icon(label, x, y, fc, sc, radius=0.20, fs=10):
            """Small circle icon with centred label."""
            c = Circle(radius=radius, fill_color=fc, fill_opacity=0.85,
                       stroke_color=sc, stroke_width=1.5)
            t = Text(label, font_size=fs, color=BLACK, weight=BOLD)
            return VGroup(c, t).move_to([x, y, 0])

        def _mk_soc_line(soc, axes, color):
            """always_redraw SOC curve extending as ht advances."""
            def _draw():
                h = int(np.clip(ht.get_value(), 1, HOURS))
                pts = [axes.c2p(j, soc[j]) for j in range(h)]
                if len(pts) < 2:
                    pts = [axes.c2p(0, soc[0])] * 2
                return (VMobject()
                        .set_points_smoothly(pts)
                        .set_stroke(color, 2.5))
            return always_redraw(_draw)

        def _mk_cost(arr, cx_, color):
            """always_redraw $ ticker."""
            def _draw():
                h = int(np.clip(ht.get_value(), 0, HOURS - 1))
                return Text(
                    "${:,.1f}".format(arr[h]),
                    font_size=24, color=color, weight=BOLD,
                ).move_to([cx_, -2.50, 0])
            return always_redraw(_draw)

        # ── build columns ───────────────────────────────────────
        statics  = VGroup()          # FadeIn'd once
        dynamics = []                # self.add'd (updaters)

        for ci in range(3):
            cx    = CX[ci]
            col   = COLORS[ci]
            name  = NAMES[ci]
            _soc  = soc_arrays[ci]
            _cost = cost_arrays[ci]
            _ess  = ess_arrays[ci]
            _dg   = dg_arrays[ci]
            _grid = grid_arrays[ci]

            # ─── panel & header ───────────────────────────────
            panel = RoundedRectangle(
                width=CW, height=7.1, corner_radius=0.10,
                fill_color="#080818", fill_opacity=0.45,
                stroke_color=col, stroke_width=1.2,
            ).move_to([cx, -0.05, 0])

            header = Text(name, font_size=28, weight=BOLD, color=col)
            header.move_to([cx, 3.15, 0])

            # ─── plant diagram  (centre-y ≈ 1.85) ────────────
            PCY = 1.85

            # sources — top row
            pv   = _circ_icon("PV",  cx - 1.30, PCY + 0.55, YELLOW_D, YELLOW_A)
            wt   = _circ_icon("WT",  cx - 0.60, PCY + 0.55, TEAL_D,   TEAL_A)
            dg13 = _rect_icon("DG1-3", cx + 0.20, PCY + 0.55, GREY_D, GREY_B, w=0.58)

            # DG4 — kept separate so we can colour-shift it
            dg4_rect = RoundedRectangle(
                width=0.46, height=0.26, corner_radius=0.04,
                fill_color=GREY_D, fill_opacity=0.60,
                stroke_color=GREY_B, stroke_width=1.2,
            )
            dg4_txt = Text("DG4", font_size=9, color=WHITE, weight=BOLD)
            dg4     = VGroup(dg4_rect, dg4_txt).move_to([cx + 1.05, PCY + 0.55, 0])

            # bus bar + drop lines
            bus = Line([cx - 1.50, PCY, 0], [cx + 1.50, PCY, 0],
                       stroke_color=GREY_C, stroke_width=1.5)
            drops = VGroup(*[
                Line([x, PCY + 0.33, 0], [x, PCY + 0.02, 0],
                     stroke_color=GREY_C, stroke_width=1)
                for x in (cx - 1.30, cx - 0.60, cx + 0.20, cx + 1.05)
            ])

            # load (house polygon)
            house = Polygon(
                [0,  0.22, 0], [-0.28,  0.02, 0],
                [-0.28, -0.22, 0], [ 0.28, -0.22, 0], [0.28, 0.02, 0],
                fill_color="#1A237E", fill_opacity=0.80,
                stroke_color="#5C6BC0", stroke_width=1.5,
            )
            load_txt = Text("LOAD", font_size=8, color=WHITE)
            load_txt.move_to(house.get_center() + DOWN * 0.04)
            load_icon = VGroup(house, load_txt).move_to([cx, PCY - 0.50, 0])
            load_drop = Line([cx, PCY - 0.02, 0], [cx, PCY - 0.28, 0],
                             stroke_color=GREY_C, stroke_width=1)

            # battery (ESS)
            batt = _rect_icon("ESS", cx - 1.15, PCY - 0.50,
                              "#1B5E20", "#66BB6A", w=0.50)
            batt_drop = Line([cx - 1.15, PCY - 0.02, 0],
                             [cx - 1.15, PCY - 0.37, 0],
                             stroke_color=GREY_C, stroke_width=1)

            # grid
            grid_ic = _rect_icon("GRID", cx + 1.15, PCY - 0.50,
                                 "#4A0000", "#EF5350", w=0.48)
            grid_drop = Line([cx + 1.15, PCY - 0.02, 0],
                             [cx + 1.15, PCY - 0.37, 0],
                             stroke_color=GREY_C, stroke_width=1)

            # flow arrows  (start hidden; updaters toggle opacity)
            batt_arrow = Arrow(
                start=[cx - 0.87, PCY - 0.50, 0],
                end  =[cx - 0.30, PCY - 0.50, 0],
                buff=0, color=GREEN_A, stroke_width=4,
                max_tip_length_to_length_ratio=0.35,
            ).set_opacity(0)

            grid_arrow = Arrow(
                start=[cx + 0.88, PCY - 0.50, 0],
                end  =[cx + 0.30, PCY - 0.50, 0],
                buff=0, color=RED_A, stroke_width=4,
                max_tip_length_to_length_ratio=0.35,
            ).set_opacity(0)

            # ─── updaters  (factory funcs avoid late-binding) ─
            def _mk_batt_u(arr):
                def _u(mob):
                    h = int(np.clip(ht.get_value(), 0, HOURS - 1))
                    mob.set_opacity(0.95 if arr[h] < -0.5 else 0.04)
                return _u

            def _mk_grid_u(arr):
                def _u(mob):
                    h = int(np.clip(ht.get_value(), 0, HOURS - 1))
                    mob.set_opacity(0.95 if arr[h] > 1.0 else 0.04)
                return _u

            def _mk_dg4_u(arr, rect):
                def _u(mob):
                    h = int(np.clip(ht.get_value(), 0, HOURS - 1))
                    if arr[h, 3] > 0.5:
                        rect.set_fill(ORANGE, opacity=0.90)
                        rect.set_stroke(ORANGE, width=2.5)
                    else:
                        rect.set_fill(GREY_D, opacity=0.60)
                        rect.set_stroke(GREY_B, width=1.2)
                return _u

            batt_arrow.add_updater(_mk_batt_u(_ess))
            grid_arrow.add_updater(_mk_grid_u(_grid))
            dg4.add_updater(_mk_dg4_u(_dg, dg4_rect))

            plant = VGroup(
                pv, wt, dg13, dg4,
                bus, drops,
                load_icon, load_drop,
                batt, batt_drop,
                grid_ic, grid_drop,
            )

            # ─── SOC graph  (centre-y ≈ −0.85) ───────────────
            soc_axes = Axes(
                x_range=[0, 72, 24],
                y_range=[0, 1.0, 0.25],
                x_length=3.50, y_length=1.60,
                axis_config={
                    "include_numbers": True,
                    "font_size": 12,
                    "color": GREY_B,
                },
                tips=False,
            ).move_to([cx, -0.85, 0])

            soc_lbl = Text("Battery SOC", font_size=10, color=GREY_A)
            soc_lbl.next_to(soc_axes, UP, buff=0.06)

            # safety bounds
            lb = DashedLine(
                soc_axes.c2p(0, 0.15), soc_axes.c2p(72, 0.15),
                stroke_color="#FF5252", stroke_width=0.8, dash_length=0.06)
            ub = DashedLine(
                soc_axes.c2p(0, 0.98), soc_axes.c2p(72, 0.98),
                stroke_color="#FF5252", stroke_width=0.8, dash_length=0.06)
            lb_t = Text("0.15", font_size=7, color="#FF5252").next_to(lb, LEFT, buff=0.04)
            ub_t = Text("0.98", font_size=7, color="#FF5252").next_to(ub, LEFT, buff=0.04)

            # day-boundary markers
            day_marks = VGroup(*[
                DashedLine(
                    soc_axes.c2p(dx, 0), soc_axes.c2p(dx, 1.0),
                    stroke_color=GREY_E, stroke_width=0.5, dash_length=0.04)
                for dx in (24, 48)
            ])

            soc_line = _mk_soc_line(_soc, soc_axes, col)

            soc_group = VGroup(soc_axes, soc_lbl, lb, ub, lb_t, ub_t, day_marks)

            # ─── cost counter ─────────────────────────────────
            cost_title = Text("Net Cost", font_size=12, color=GREY_A, weight=BOLD)
            cost_title.move_to([cx, -2.15, 0])

            cost_disp = _mk_cost(_cost, cx, col)

            # ─── collect ──────────────────────────────────────
            statics.add(panel, header, plant, soc_group, cost_title)
            dynamics.extend([soc_line, cost_disp, batt_arrow, grid_arrow])

        # ── DDPG constraint-violation flash ─────────────────────
        ddpg_flash = RoundedRectangle(
            width=CW + 0.20, height=7.30, corner_radius=0.12,
            stroke_color=RED, stroke_width=6,
            fill_color=RED, fill_opacity=0,
        ).move_to([CX[2], -0.05, 0])
        ddpg_flash.set_stroke(opacity=0)

        self._flash_alpha = 0.0
        self._flash_hour  = -1

        def _flash_updater(mob, dt):
            h = int(np.clip(ht.get_value(), 0, HOURS - 1))
            if h != self._flash_hour:
                self._flash_hour = h
                if pen_ddpg[h] > 0:
                    self._flash_alpha = 1.0
            self._flash_alpha = max(0.0, self._flash_alpha - dt * 5)
            mob.set_stroke(opacity=self._flash_alpha)
            mob.set_fill(opacity=self._flash_alpha * 0.10)

        ddpg_flash.add_updater(_flash_updater)

        # ── baseline (non-DRL) reference ────────────────────────
        base_ref = always_redraw(lambda: Text(
            "Baseline (No-Storage):  ${:,.1f}".format(
                cost_base[int(np.clip(ht.get_value(), 0, HOURS - 1))]),
            font_size=13, color=GREY_B,
        ).move_to([0, -3.20, 0]))

        # ── assemble & animate ──────────────────────────────────
        self.play(
            FadeIn(statics),
            FadeIn(clock),
            FadeIn(subtitle),
            FadeIn(ddpg_flash),
            FadeIn(base_ref),
            run_time=2,
        )

        for m in dynamics:
            self.add(m)

        # main sweep: hour 0 → 72 in 18 seconds
        self.play(
            ht.animate.set_value(HOURS),
            run_time=18,
            rate_func=linear,
        )

        self.wait(2)
