import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

MU = 3.5316e12  # m^3/s^2; stock Kerbin
R = 600_000.0  # m
ATM = 70_000.0  # m
POS = ["X_m", "Y_m", "Z_m"]
VEL = ["Vx_m_s", "Vy_m_s", "Vz_m_s"]


def load_data(path):
    raw = pd.read_csv(path)
    if raw.isna().any().any():
        raise ValueError("Missing values in telemetry")
    data = raw.drop_duplicates().copy()
    if data["UT_s"].duplicated().any():
        raise ValueError("Conflicting records at the same UT")
    if not data["UT_s"].is_monotonic_increasing:
        raise ValueError("UT must be increasing")
    if set(data["Body"]) != {"Kerbin"}:
        raise ValueError("This first module accepts Kerbin-only telemetry")
    data = data.reset_index(drop=True)
    data["Time_s"] = data["UT_s"] - data["UT_s"].iloc[0]
    return raw, data


def rhs(t, state):
    r, v = state[:3], state[3:]
    return np.concatenate((v, -MU * r / np.linalg.norm(r)**3))


def integrate(t, state, rtol=1e-10, atol=1e-7):
    result = solve_ivp(rhs, (t[0], t[-1]), state, t_eval=t,
                       method="RK45", rtol=rtol, atol=atol)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T


def coast_segment(data):
    mask = ((data["Altitude_m"] >= ATM) & (data["Thrust_N"] == 0))
    groups = mask.ne(mask.shift()).cumsum()
    candidates = [g for _, g in data[mask].groupby(groups[mask]) if len(g) >= 2]
    if not candidates:
        raise ValueError("No coast segment outside atmosphere")
    return max(candidates, key=lambda g: g["UT_s"].iloc[-1] - g["UT_s"].iloc[0]).copy()


def test_circular():
    radius = R + 100_000
    speed = np.sqrt(MU / radius)
    period = 2*np.pi*np.sqrt(radius**3 / MU)
    t = np.linspace(0, period, 1001)
    state = np.array([radius, 0., 0., 0., speed, 0.])
    y = integrate(t, state)
    analytic = np.column_stack((radius*np.cos(2*np.pi*t/period),
                                radius*np.sin(2*np.pi*t/period), np.zeros_like(t)))
    err = np.max(np.linalg.norm(y[:, :3] - analytic, axis=1))
    assert err < 0.1, f"Circular orbit position error: {err}"
    return err


def save_plots(data, comparison, output):
    t = data["Time_s"]
    for column, scale, label, name in [
        ("Altitude_m", 1000, "Altitude (km)", "altitude"),
        ("Mass_kg", 1000, "Mass (t)", "mass"),
        ("Thrust_N", 1000, "Thrust (kN)", "thrust"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, data[column] / scale)
        ax.set(xlabel="Time since recording start (s)", ylabel=label)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, data["OrbitalSpeed_m_s"], label="Orbital speed")
    ax.plot(t, data["SurfaceSpeed_m_s"], label="Surface speed")
    ax.set(xlabel="Time since recording start (s)", ylabel="Speed (m/s)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "speed.png", dpi=150)
    plt.close(fig)

    t = comparison["Elapsed_s"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, comparison["Altitude_KSP_m"] / 1000, label="KSP")
    ax.plot(t, comparison["Altitude_model_m"] / 1000, "--", label="RK45")
    ax.set(xlabel="Coast time (s)", ylabel="Altitude (km)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "coast_altitude.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, comparison["Position_error_m"])
    ax.set(xlabel="Coast time (s)", ylabel="Position error (m)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "coast_position_error.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/Mariner9_test_02.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw, data = load_data(args.csv)
    data.to_csv(args.out / "cleaned.csv", index=False)
    coast = coast_segment(data)
    t = coast["UT_s"].to_numpy() - coast["UT_s"].iloc[0]
    r = coast[POS].to_numpy()
    v = coast[VEL].to_numpy()
    initial = np.r_[r[0], v[0]]
    y = integrate(t, initial)
    fine = integrate(t, initial, rtol=1e-12, atol=1e-9)
    er = np.linalg.norm(y[:, :3] - r, axis=1)
    ev = np.linalg.norm(y[:, 3:] - v, axis=1)
    energy = np.sum(y[:, 3:]**2, axis=1)/2 - MU/np.linalg.norm(y[:, :3], axis=1)
    angular = np.linalg.norm(np.cross(y[:, :3], y[:, 3:]), axis=1)
    comparison = pd.DataFrame({
        "UT_s": coast["UT_s"].to_numpy(), "Elapsed_s": t,
        "Altitude_KSP_m": coast["Altitude_m"].to_numpy(),
        "Altitude_model_m": np.linalg.norm(y[:, :3], axis=1) - R,
        "Position_error_m": er, "Velocity_error_m_s": ev,
    })
    for i, col in enumerate(POS + VEL):
        comparison[col + "_KSP"] = coast[col].to_numpy()
        comparison[col + "_model"] = y[:, i]
    comparison.to_csv(args.out / "coast_comparison.csv", index=False)
    save_plots(data, comparison, args.out)
    circle_error = test_circular()
    lines = [
        f"Raw rows: {len(raw)}; unique rows: {len(data)}",
        f"Coast samples: {len(coast)}",
        f"Coast MET: {coast['MET_s'].iloc[0]:.2f} to {coast['MET_s'].iloc[-1]:.2f} s",
        f"Coast duration: {t[-1]:.2f} s",
        f"Position error final / RMS / max (m): {er[-1]:.6f} / {np.sqrt(np.mean(er**2)):.6f} / {er.max():.6f}",
        f"Velocity error final / RMS / max (m/s): {ev[-1]:.6f} / {np.sqrt(np.mean(ev**2)):.6f} / {ev.max():.6f}",
        f"Max relative energy drift: {np.max(np.abs(energy-energy[0]))/abs(energy[0]):.3e}",
        f"Max relative angular momentum magnitude drift: {np.max(np.abs(angular-angular[0]))/angular[0]:.3e}",
        f"Max position difference with tighter tolerances (m): {np.max(np.linalg.norm(y[:,:3]-fine[:,:3],axis=1)):.6f}",
        f"Circular-orbit analytical test max position error (m): {circle_error:.6f}",
    ]
    text = "\n".join(lines)
    print(text)
    (args.out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
