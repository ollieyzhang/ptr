"""Draw the StatefulGRU reward-model and the SAC policy/critic network figures."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]

C = dict(inp="#DCEBFA", enc="#FBE5C8", core="#D9F0D9", out="#F6D5D5",
         frozen="#E3DDF3", note="#555555", edge="#333333")


def box(ax, x, y, w, h, text, fc, fs=10, ls="-", bold=False, ec=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=fc, ec=ec or C["edge"], lw=1.4, ls=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p0, p1, text=None, fs=8.5, rad=0.0, ls="-", color=None, toff=(0, 0.12)):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.5,
                        color=color or C["edge"], ls=ls,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text,
                ha="center", va="bottom", fontsize=fs, color=C["note"])


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bot(b): return (b[0] + b[2] / 2, b[1])


# =====================================================================
# Figure 1: StatefulGRU reward model
# =====================================================================
fig, ax = plt.subplots(figsize=(17.4, 7.6))
ax.set_xlim(0, 17.4); ax.set_ylim(-0.4, 7.2); ax.axis("off")
ax.text(8.5, 6.95, "Reward model: StatefulGRU  (one forward step per 5 Hz control tick)",
        ha="center", fontsize=15, fontweight="bold")

# inputs
tw = box(ax, 0.2, 4.7, 2.6, 1.0, "Twist  (6)\n[vx vy vz wx wy wz]\npose-difference, tip frame", C["inp"])
wr = box(ax, 0.2, 2.9, 2.6, 1.0, "Wrench window  (40 x 6)\n[Fx Fy Fz Tx Ty Tz]\ngripper-tip frame", C["inp"])
po = box(ax, 0.2, 1.1, 2.6, 1.0, "Pose  (6)   medium only\nx y z roll pitch yaw\nin EEF-target (jig) frame", C["inp"], ls="--")
ax.text(0.2, 0.5, "Preprocess: wrench high-pass (alpha 0.1),\nall features z-scored, clipped at 10",
        ha="left", va="center", fontsize=8.5, color=C["note"])
ax.text(1.5, 6.15, "INPUT (per tick)", ha="center", fontsize=11, fontweight="bold", color="#1f4e79")

# wrench encoder
we = box(ax, 3.6, 2.55, 3.3, 1.7,
         "WrenchEncoder\nConv1d 6 -> 16 -> 32 -> 16\nkernel 5, BatchNorm, ReLU\nkeep LAST time step\nLinear 16 -> 30", C["enc"])
arrow(ax, right(wr), left(we))

# concat
cc = box(ax, 7.5, 2.9, 1.8, 2.3, "Concat\n\ntwist 6\n+ wrench emb 30\n(+ pose 6)\n= 36  (42)", C["core"], fs=9.5)
arrow(ax, right(we), (cc[0], 3.45))
arrow(ax, right(tw), (cc[0], 4.85), rad=-0.0)
arrow(ax, right(po), (cc[0] + 0.3, cc[1]), rad=0.25, ls="--")

# input proj
ip = box(ax, 9.8, 3.35, 1.3, 1.4, "Linear\n36 (42)\n-> 256", C["core"])
arrow(ax, right(cc), left(ip))

# gru
gr = box(ax, 11.3, 3.15, 1.9, 1.8, "GRU\n1 layer\nhidden 256\n(dropout 0.2)", C["core"], bold=True)
arrow(ax, right(ip), left(gr))
# recurrent loop
ax.add_patch(FancyArrowPatch((12.6, 4.95), (11.9, 4.95), arrowstyle="-|>", mutation_scale=14,
                             lw=1.5, color="#a33", connectionstyle="arc3,rad=1.6"))
ax.text(12.25, 6.15, "hidden state h(t-1) -> h(t)\ncarried over the whole episode\n(reset to zero at reset())",
        ha="center", va="center", fontsize=8.8, color="#a33")

# head
hd = box(ax, 13.7, 3.15, 1.7, 1.8, "MLP head\nLinear 256->256\nReLU, Dropout 0.2\nLinear 256->1", C["core"])
arrow(ax, right(gr), left(hd))

ot = box(ax, 15.75, 3.45, 1.3, 1.2, "sigmoid\n\nP(success)", C["out"], bold=True)
arrow(ax, right(hd), left(ot))
ax.text(16.4, 5.0, "OUTPUT", ha="center", fontsize=11, fontweight="bold", color="#8b1a1a")

# uses of the output
r1 = box(ax, 13.4, 1.75, 3.9, 0.7, "Dense RL reward:  r(t) = P(success)", C["out"], fs=9.5)
r2 = box(ax, 13.4, 0.55, 3.9, 0.85, "Episode ends when P >= 0.8 (0.85 medium)\nfor 5 steps in a row (1 s)", C["out"], fs=9)
arrow(ax, bot(ot), (bot(ot)[0], 2.45))
arrow(ax, bot(r1), top(r2))
ax.text(7.0, -0.2, "Training: BCE loss (positive-weighted), lr 2e-3, 80 epochs, label smoothing 0.01; "
        "grouped leave-one-episode-out eval, then train-final on all clips.",
        ha="center", fontsize=9, color=C["note"])
fig.savefig(f"{OUT}/stategru_reward_model.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(f"{OUT}/stategru_reward_model.svg", bbox_inches="tight", facecolor="white")
plt.close(fig)


# =====================================================================
# Figure 2: policy / critic with contact TCN encoder + pose
# =====================================================================
fig, ax = plt.subplots(figsize=(19.6, 9.6))
ax.set_xlim(0, 19.6); ax.set_ylim(0, 9.4); ax.axis("off")
ax.text(9.8, 9.15, "Policy network (SAC): shared state encoder -> actor and critic ensemble",
        ha="center", fontsize=15, fontweight="bold")

st = box(ax, 0.2, 3.9, 2.0, 1.5, "State  (1235)\nobservation\n(1, 1235)", C["inp"], bold=True)

# split
win = box(ax, 2.8, 5.55, 2.6, 1.55,
          "Window block  (1230)\n5 ticks x 246\nper tick: twist 6 +\nwrench 40x6 = 240", C["inp"])
pose = box(ax, 2.8, 1.8, 3.2, 1.6,
           "Pose block  (5), current tick\nx  y  z  sin(yaw)  cos(yaw)\nEEF-target frame\n(3D: 4 dims;  6D: 7 dims)", C["inp"], fs=9.5)
arrow(ax, (st[0] + st[2], 4.9), left(win))
arrow(ax, (st[0] + st[2], 4.4), left(pose))

# encoder frame
ax.add_patch(FancyBboxPatch((5.75, 3.55), 5.5, 5.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="#F4F0FB", ec="#6a4fb3", lw=1.8, ls="--"))
ax.text(8.5, 8.2, "Contact-state encoder  (Flax port of the pretrained TCN,\nwarm-started, FROZEN during RL)",
        ha="center", va="center", fontsize=9, fontweight="bold", color="#4b3a8a")

w2 = box(ax, 5.95, 6.05, 2.1, 1.35, "per tick\nWrenchEncoder\nConv 16-32-16, k5\nLayerNorm, last step\nLinear -> 16", C["enc"], fs=8.5)
tw2 = box(ax, 5.95, 4.65, 2.1, 0.8, "twist (6) passthrough", C["enc"], fs=9)
arrow(ax, right(win), (5.95, 6.7))
arrow(ax, right(win), (5.95, 5.05), rad=-0.35)

cat = box(ax, 8.3, 5.1, 1.0, 1.8, "Concat\n6 + 16\n= 22", C["core"], fs=9)
arrow(ax, right(w2), (cat[0], 6.4))
arrow(ax, right(tw2), (cat[0], 5.4))

tcn = box(ax, 9.5, 4.6, 1.4, 2.8, "1x1 Conv\n22 -> 32\n\nTemporal\nBlock x1\ncausal conv\nk3, dil 1\nx2, LayerNorm\nReLU, residual", C["core"], fs=8.2)
arrow(ax, right(cat), left(tcn))

lat = box(ax, 8.6, 3.75, 2.2, 0.7, "last tick -> Linear -> 30", C["core"], fs=9)
arrow(ax, bot(tcn), (tcn[0] + tcn[2] / 2, 4.45), rad=0)
ax.text(9.7, 4.52, "", fontsize=1)

lat_out = box(ax, 11.5, 4.7, 1.5, 1.0, "contact_latent\n(30)", C["frozen"], bold=True, fs=9.5)
arrow(ax, right(lat), (lat_out[0], 4.9), rad=0.0)

# concat with pose
cat2 = box(ax, 13.3, 2.0, 1.3, 3.1, "Concat\n30 + 5\n= 35\n\nencoder\noutput", C["core"], bold=True, fs=9.5)
arrow(ax, right(lat_out), (cat2[0], 4.6))
arrow(ax, right(pose), (cat2[0], 2.6), rad=0.0)
ax.text(9.4, 2.72, "pose is NOT encoded: it goes straight to the policy\n(current reading already fixes position / orientation)",
        ha="center", fontsize=9, color=C["note"])

# actor
ac_in = (cat2[0] + cat2[2], 4.4)
ac = box(ax, 15.5, 6.7, 3.3, 1.5, "ACTOR\nMLP 256 -> 256\n(LayerNorm, tanh)", C["core"], bold=True, fs=9.5)
ao = box(ax, 15.5, 5.2, 3.3, 1.0, "mean, log-std (4)\ntanh-Gaussian\n-> action a  (4D)", C["out"], fs=9)
arrow(ax, (cat2[0] + cat2[2], 4.75), left(ac), rad=-0.15)
arrow(ax, bot(ac), top(ao))
ax.text(17.15, 4.95, "a = [vx, vy, vz, yaw rate] in [-1, 1],\nscaled by MAX_SPEED to a velocity command",
        ha="center", va="top", fontsize=8.3, color=C["note"])

# critic
cr_cat = box(ax, 15.5, 2.9, 3.3, 0.75, "Concat [encoder out 35, action 4]", C["core"], fs=8.8)
cr = box(ax, 15.5, 1.5, 3.3, 1.1, "CRITIC ensemble: 10 x MLP\n256 -> 256 -> 1\n(LayerNorm, tanh)", C["core"], bold=True, fs=9)
cq = box(ax, 15.5, 0.3, 3.3, 0.75, "Q(s,a): min over 2 random members", C["out"], fs=8.8)
arrow(ax, (cat2[0] + cat2[2], 3.0), left(cr_cat), rad=0.1)
arrow(ax, bot(cr_cat), top(cr))
arrow(ax, bot(cr), top(cq))
arrow(ax, right(ao), right(cr_cat), rad=-0.5, ls="--", color="#a33")
ax.text(19.15, 4.0, "a", color="#a33", fontsize=11)

ax.text(0.2, 1.0, "One encoder instance is shared by actor and critic (HIL-SERL convention).\n"
        "Pretrained on the demo clips (window 5, success classification head), then frozen:\n"
        "only the actor MLP and the critic MLPs are trained by RL.",
        fontsize=9.3, color=C["note"], va="center")
ax.text(0.2, 0.2, "SAC: discount 0.97, batch 256, initial temperature 1.0, critic-to-actor ratio 20, demo + online replay buffers",
        ha="left", fontsize=9.3, color=C["note"])

fig.savefig(f"{OUT}/policy_network.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(f"{OUT}/policy_network.svg", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("ok")
