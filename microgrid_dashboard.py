"""
microgrid_dashboard.py  –  Manim Community Edition
72-Hour Microgrid Performance Dashboard
Animated using real pretrained RL controllers (SAC, PPO, DDPG).

Usage:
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

# For DDPG we need the raw PyTorch agent
_env_tmp = MicrogridEnv()
state_dim = _env_tmp.observation_space.shape[0]   # 6
action_dim = _env_tmp.action_space.shape[0]        # 5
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
HOURS = 72                   # 3 × 24-h days
BASE_SEEDS = [100, 200, 300] # one seed per day

def simulate_72h(policy_fn, label="agent"):
    """Run 3 chained 24-h episodes keeping SOC continuous."""
    env = MicrogridEnv()
    loads      = np.zeros(HOURS, dtype=np.float32)
    prices     = np.zeros(HOURS, dtype=np.float32)
    socs       = np.zeros(HOURS, dtype=np.float32)
    cum_costs  = np.zeros(HOURS, dtype=np.float32)

    running_cost = 0.0
    carry_soc    = 0.3          # initial SOC on day-1

    for day_idx, seed in enumerate(BASE_SEEDS):
        obs, _ = env.reset(seed=seed)
        env.soc = carry_soc     # preserve SOC across days

        for step in range(24):
            hour = day_idx * 24 + step

            # Record BEFORE the step
            load_val, _, _, price_val = env.current_trace[env.current_step]
            loads[hour]  = load_val
            prices[hour] = price_val
            socs[hour]   = env.soc

            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)

            step_cost = info["c_dg_total"] + info["c_grid"] + info["c_pen"]
            running_cost += step_cost
            cum_costs[hour] = running_cost

        carry_soc = env.soc     # hand SOC to the next day

    return loads, prices, socs, cum_costs


# --- Policy wrappers ------------------------------------------------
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

ld_sac,  pr_sac,  soc_sac,  cost_sac  = simulate_72h(sac_policy,  "SAC")
ld_ppo,  pr_ppo,  soc_ppo,  cost_ppo  = simulate_72h(ppo_policy,  "PPO")
ld_ddpg, pr_ddpg, soc_ddpg, cost_ddpg = simulate_72h(ddpg_policy, "DDPG")
ld_base, pr_base, soc_base, cost_base = simulate_72h(baseline_policy, "Baseline")

# Use the SAC trace as the shared Load / Price reference (same seeds)
load_trace  = ld_sac
price_trace = pr_sac

print("Simulation complete.")


# =====================================================================
# 4. MANIM SCENE
# =====================================================================
class MicrogridDashboard(Scene):
    def construct(self):
        # ------- colour palette -----------------------------------
        COL_LOAD   = BLUE
        COL_PRICE  = ORANGE
        COL_SAC    = GREEN
        COL_PPO    = YELLOW
        COL_DDPG   = RED
        COL_BASE   = GREY

        # ------- title --------------------------------------------
        title = Text(
            "72-Hour Microgrid RL Dashboard",
            font_size=36,
            weight=BOLD,
        ).to_edge(UP, buff=0.25)
        self.play(Write(title), run_time=1)

        # ------- time tracker -------------------------------------
        hour_tracker = ValueTracker(0)

        # ===========================================================
        #  TOP AXES  –  Load & Grid Price
        # ===========================================================
        top_axes = Axes(
            x_range=[0, 72, 12],
            y_range=[0, max(load_trace) * 1.15, 20],
            x_length=10,
            y_length=2.5,
            axis_config={"include_numbers": True, "font_size": 20},
            tips=False,
        ).shift(UP * 1.1)

        top_x_label = top_axes.get_x_axis_label(
            Text("Hour", font_size=18), edge=DOWN, direction=DOWN, buff=0.15
        )
        top_y_label = top_axes.get_y_axis_label(
            Text("kW / $/kWh", font_size=18), edge=LEFT, direction=LEFT, buff=0.15
        )

        # Price uses a secondary visual scale so it fits on the same axes
        price_scale = max(load_trace) / (max(price_trace) + 1e-6)

        def _make_line(data, axes, color, scale=1.0):
            """Return an always_redraw line sliced to current hour."""
            def _draw():
                h = int(np.clip(hour_tracker.get_value(), 1, HOURS))
                pts = [
                    axes.c2p(i, data[i] * scale)
                    for i in range(h)
                ]
                if len(pts) < 2:
                    pts = [axes.c2p(0, 0), axes.c2p(0, 0)]
                return VMobject().set_points_smoothly(pts).set_stroke(color, 2)
            return always_redraw(_draw)

        load_line  = _make_line(load_trace,  top_axes, COL_LOAD)
        price_line = _make_line(price_trace, top_axes, COL_PRICE, scale=price_scale)

        # legend (top)
        legend_top = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=COL_LOAD, stroke_width=3),
                   Text("Load (kW)", font_size=16, color=COL_LOAD)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=COL_PRICE, stroke_width=3),
                   Text("Price (scaled)", font_size=16, color=COL_PRICE)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.6).next_to(top_axes, UP, buff=0.15).shift(RIGHT * 1)

        # ===========================================================
        #  BOTTOM AXES  –  SOC
        # ===========================================================
        bot_axes = Axes(
            x_range=[0, 72, 12],
            y_range=[0, 1.0, 0.2],
            x_length=10,
            y_length=2.5,
            axis_config={"include_numbers": True, "font_size": 20},
            tips=False,
        ).shift(DOWN * 2.1)

        bot_x_label = bot_axes.get_x_axis_label(
            Text("Hour", font_size=18), edge=DOWN, direction=DOWN, buff=0.15
        )
        bot_y_label = bot_axes.get_y_axis_label(
            Text("SOC", font_size=18), edge=LEFT, direction=LEFT, buff=0.15
        )

        soc_sac_line  = _make_line(soc_sac,  bot_axes, COL_SAC)
        soc_ppo_line  = _make_line(soc_ppo,  bot_axes, COL_PPO)
        soc_ddpg_line = _make_line(soc_ddpg, bot_axes, COL_DDPG)

        legend_bot = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=COL_SAC, stroke_width=3),
                   Text("SAC", font_size=16, color=COL_SAC)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=COL_PPO, stroke_width=3),
                   Text("PPO", font_size=16, color=COL_PPO)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=COL_DDPG, stroke_width=3),
                   Text("DDPG", font_size=16, color=COL_DDPG)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.5).next_to(bot_axes, UP, buff=0.15).shift(RIGHT * 1.5)

        # ===========================================================
        #  COST TICKERS
        # ===========================================================
        cost_label = Text("Cumulative Net Cost ($)", font_size=18, weight=BOLD)
        cost_label.to_edge(RIGHT, buff=0.35).shift(UP * 0.3)

        def _make_cost_ticker(data, color, label_text, y_shift):
            lbl = Text(label_text, font_size=16, color=color)
            num = DecimalNumber(0, num_decimal_places=1, font_size=22, color=color)

            def _update(m):
                h = int(np.clip(hour_tracker.get_value(), 0, HOURS - 1))
                m.set_value(data[h])

            num.add_updater(_update)
            grp = VGroup(lbl, num).arrange(RIGHT, buff=0.15)
            grp.next_to(cost_label, DOWN, buff=0.25 + y_shift)
            return grp, num

        ticker_sac,  dn_sac  = _make_cost_ticker(cost_sac,  COL_SAC,  "SAC:",  0.0)
        ticker_ppo,  dn_ppo  = _make_cost_ticker(cost_ppo,  COL_PPO,  "PPO:",  0.35)
        ticker_ddpg, dn_ddpg = _make_cost_ticker(cost_ddpg, COL_DDPG, "DDPG:", 0.70)
        ticker_base, dn_base = _make_cost_ticker(cost_base, COL_BASE, "Base:", 1.05)

        # Hour readout
        hour_lbl = Text("Hour: ", font_size=20, weight=BOLD).to_edge(LEFT, buff=0.4).shift(DOWN * 3.3)
        hour_num = DecimalNumber(0, num_decimal_places=0, font_size=22)
        hour_num.next_to(hour_lbl, RIGHT, buff=0.1)
        hour_num.add_updater(lambda m: m.set_value(hour_tracker.get_value()))

        # ===========================================================
        #  ASSEMBLE AND ANIMATE
        # ===========================================================
        self.play(
            FadeIn(top_axes), FadeIn(top_x_label), FadeIn(top_y_label),
            FadeIn(bot_axes), FadeIn(bot_x_label), FadeIn(bot_y_label),
            FadeIn(legend_top), FadeIn(legend_bot),
            FadeIn(cost_label),
            FadeIn(ticker_sac), FadeIn(ticker_ppo),
            FadeIn(ticker_ddpg), FadeIn(ticker_base),
            FadeIn(hour_lbl), FadeIn(hour_num),
            run_time=1.5,
        )

        self.add(load_line, price_line,
                 soc_sac_line, soc_ppo_line, soc_ddpg_line)

        # Main sweep: 0 → 72 in 15 seconds
        self.play(
            hour_tracker.animate.set_value(HOURS),
            run_time=15,
            rate_func=linear,
        )

        self.wait(2)
