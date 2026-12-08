"""Figure 7 (zeros_vs_widths.pdf) from the JSON files of the three scan scripts.
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5, "axes.labelsize": 9,
                     "legend.fontsize": 6.8, "xtick.labelsize": 8, "ytick.labelsize": 8})
A2 = json.load(open("scan_widths.json")); A3 = json.load(open("scan_detuned_window.json"))
def panel(ax, lab, loc=None):
    ax.set_title(f"({lab})", loc="left", fontsize=9, pad=4)
fig, axs3 = plt.subplots(1, 3, figsize=(7.2, 2.6)); axs = np.array([[axs3[0], axs3[1]], [axs3[2], None]], dtype=object)
# (a) number of zeros versus kappa
A4 = json.load(open("scan_ideal_path.json")); X = A4["extend"]
ax = axs[0,0]
g = np.array(A2["kappa_scan"]["generic"]); gx = np.array([r for r in A3["generic_extra"]] + X["generic"])
ge = np.vstack([g[:,:2], gx])
ax.plot(ge[:,0], ge[:,1], "o-", color="C0", ms=3.5, lw=1, label=r"$\sigma=0.1\ell$, exact")
ax.plot(g[:,0], g[:,2], "o--", color="C0", mfc="none", ms=3.5, lw=0.8, label=r"$\sigma=0.1\ell$, single peak")
for key, mk, col, lab in [("tuned", "s", "C3", r"$a=2/3$ (tuned)"), ("detuned+0.0005", "D", "C1", r"$a=2/3+0.0005$"),
                          ("detuned+0.002", "^", "C2", r"$a=2/3+0.002$"), ("detuned-0.002", "v", "C4", r"$a=2/3-0.002$")]:
    r = np.array(A3["kappa_scan"][key] if key not in X else [x[:2] for x in A3["kappa_scan"][key]] + X[key])
    ax.plot(r[:,0], r[:,1], mk+"-", color=col, ms=3.5, lw=1, label=lab)
ip = np.array(A4["ideal_path"])
ax.plot(ip[:,0], ip[:,2], "*-", color="k", ms=5, lw=1, label=r"$\sigma=1/\kappa$")
ax.set_xlabel(r"$\kappa/\ell$"); ax.set_ylabel("number of zeros"); ax.set_ylim(-5, 232); ax.set_yticks([0, 25, 50, 75, 100, 125]); ax.set_xscale("log"); ax.set_xlim(0.9, 22)
from matplotlib.ticker import FixedLocator as FL, FixedFormatter as FF, NullFormatter as NF
ax.xaxis.set_minor_formatter(NF()); ax.xaxis.set_major_locator(FL([1, 2, 5, 10, 20])); ax.xaxis.set_major_formatter(FF(["1", "2", "5", "10", "20"]))
leg_a = ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.4, columnspacing=0.7, handlelength=1.5, handletextpad=0.3, borderaxespad=0.3, labelspacing=0.3); panel(ax, "a")
# (b) number of zeros versus sigma at kappa = 3 l
ax = axs[0,1]; r = np.array(A2["sigma_scan"])
ax.plot(r[:,0], r[:,1], "o-", color="C2", ms=3.5, lw=1, label="exact"); ax.plot(r[:,0], r[:,2], "o--", color="C2", mfc="none", ms=3.5, lw=0.8, label="single peak")
for mu, nu in [(1, 1), (2, 3), (3, 5), (4, 7), (4, 5)]:
    ax.axvline(np.sqrt((2*mu-nu)/nu)/(2*np.pi), color="0.6", ls=":", lw=0.8)
ax.set_xlabel(r"$\sigma/\ell$"); ax.set_ylabel("number of zeros"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88)); panel(ax, "b")
# (c) fine-tuning window versus kappa
ax = axs[1,0]; w = np.array(A3["window"])
kk = w[:,0]; ex = (w[:,3] - w[:,2])/6; fo = w[:,4]/3
ax.loglog(kk, ex, "s-", color="C3", ms=3.5, lw=1, label="exact")
ax.loglog(kk, fo, "s--", color="C3", mfc="none", ms=3.5, lw=0.8, label="first order in $\\varepsilon$")
ax.loglog(kk, ex[1]*(kk/kk[1])**-2, ":", color="k", lw=0.8, label=r"$\propto(\ell/\kappa)^2$")
for d, col in [(0.002, "C2"), (0.0005, "C1")]:
    ax.axhline(d, color=col, lw=0.8, ls="-."); ax.text(44, d*1.15, rf"$|\delta a|={d}$", color=col, fontsize=6.8, ha="right")
from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter
ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 40])); ax.xaxis.set_major_formatter(FixedFormatter(["2", "3", "5", "10", "20", "40"]))
ax.set_xlabel(r"$\kappa/\ell$"); ax.set_ylabel(r"half-width $\Delta a$ of the window"); ax.legend(frameon=False, loc="lower left"); panel(ax, "c")
fig.tight_layout()
fig.savefig("zeros_vs_widths.pdf", dpi=300)
print("window a half-widths:", np.round(ex, 6).tolist()); print("first order:", np.round(fo, 6).tolist())
