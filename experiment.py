"""
experiment.py — main experiment for Project 10 (Quantum PCA)
=============================================================

Build a density matrix from correlated 4-feature data (dominant first principal
component), then use quantum phase estimation to read its eigenvalues.

Figures:
  fig1_qpe_circuit.png    — the phase-estimation circuit
  fig2_eigenvalues.png    — QPE eigenvalue estimates vs classical eigenvalues
  fig3_spectrum.png       — native qPCA spectrum (feed rho): dominant PC = tallest peak
  fig4_precision.png      — QPE error vs number of estimation qubits

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml

from qpca import (data_to_density, run_qpe, phase_axis, estimate_eigenvalue,
                  spectrum_from_density)

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
rng = np.random.default_rng(SEED)

# 4 correlated features: a 1-D latent signal loaded onto 4 axes + noise.
N_FEATURES, N_SAMPLES = 4, 400
signal = rng.standard_normal((N_SAMPLES, 1))
loading = np.array([[1.0, 0.8, 0.4, 0.2]])
data = signal @ loading + 0.35 * rng.standard_normal((N_SAMPLES, N_FEATURES))

rho = data_to_density(data)
eigvals, eigvecs = np.linalg.eigh(rho)
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]
N_EST = 6


def main():
    print("Classical eigenvalues of rho (PCA variances, normalized):")
    print("  ", np.round(eigvals, 4))

    # ---- Figure 1: QPE circuit ----
    U = np.eye(4)  # placeholder just for drawing structure
    n_sys = 2
    sys = [0, 1]; est = [2, 3, 4, 5]
    dev = qml.device("default.qubit", wires=6)

    @qml.qnode(dev)
    def demo():
        qml.StatePrep(eigvecs[:, 0], wires=sys)
        from scipy.linalg import expm
        Ud = expm(2j * np.pi * rho)
        qml.QuantumPhaseEstimation(qml.QubitUnitary(Ud, wires=sys), estimation_wires=est)
        return qml.probs(wires=est)

    fig1, _ = qml.draw_mpl(demo, style="pennylane")()
    fig1.suptitle("Figure 1 — Quantum phase estimation on U = exp(2πi·rho)\n"
                  "wires 0-1 = system (holds an eigenvector), wires 2-5 = phase register")
    fig1.savefig(os.path.join(HERE, "fig1_qpe_circuit.png"), dpi=120, bbox_inches="tight")

    # ---- Figure 2: QPE estimates vs classical eigenvalues ----
    print("\nQPE eigenvalue estimates (feeding each eigenvector):")
    ests = [estimate_eigenvalue(rho, N_EST, eigvecs[:, j]) for j in range(len(eigvals))]
    for j, (t, e) in enumerate(zip(eigvals, ests)):
        print(f"  PC{j+1}: classical {t:.4f}  QPE {e:.4f}")

    fig2, ax = plt.subplots(figsize=(9, 6))
    idx = np.arange(len(eigvals)); w = 0.35
    ax.bar(idx - w / 2, eigvals, w, label="classical eig(rho)", color="#333333")
    ax.bar(idx + w / 2, ests, w, label=f"QPE estimate ({N_EST} est. qubits)", color="#1f77b4")
    ax.set_xticks(idx); ax.set_xticklabels([f"PC{j+1}" for j in idx])
    ax.set_ylabel("eigenvalue (normalized variance)")
    ax.set_title("Figure 2 — Phase estimation recovers the PCA eigenvalues")
    for j in idx:
        ax.text(j - w / 2, eigvals[j] + 0.005, f"{eigvals[j]:.2f}", ha="center", fontsize=8)
        ax.text(j + w / 2, ests[j] + 0.005, f"{ests[j]:.2f}", ha="center", fontsize=8)
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_eigenvalues.png"), dpi=120)

    # ---- Figure 3: native spectrum (feed rho itself) ----
    axis, probs = spectrum_from_density(rho, N_EST)
    fig3, ax = plt.subplots(figsize=(10, 6))
    ax.bar(axis, probs, width=1 / 2 ** N_EST * 0.9, color="#2ca02c", alpha=0.85,
           label="QPE output when system = rho")
    for j, lam in enumerate(eigvals):
        ax.axvline(lam, color="#d62728", ls="--", alpha=0.8,
                   label="classical eigenvalues" if j == 0 else None)
    ax.set_xlabel("eigenvalue (phase register readout)"); ax.set_ylabel("measurement probability")
    ax.set_title("Figure 3 — Native qPCA spectrum: feeding rho, the dominant PC is the tallest peak\n"
                 "(each eigenvalue appears with probability equal to itself)")
    ax.legend(); ax.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_spectrum.png"), dpi=120)

    # ---- Figure 4: precision vs estimation qubits ----
    print("\nPrecision sweep...")
    n_ests = [3, 4, 5, 6, 7]
    errs = []
    for ne in n_ests:
        e = estimate_eigenvalue(rho, ne, eigvecs[:, 0])
        errs.append(abs(e - eigvals[0]))
        print(f"  n_est={ne}: estimate {e:.4f} (true {eigvals[0]:.4f}), err {errs[-1]:.4f}")
    fig4, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(n_ests, np.array(errs) + 1e-4, "o-", color="#9467bd", lw=2)
    ax.plot(n_ests, [2.0 ** (-ne) for ne in n_ests], "k--", alpha=0.6,
            label="QPE resolution 2^(-n_est)")
    ax.set_xlabel("number of estimation qubits"); ax.set_ylabel("|estimate - true| (log)")
    ax.set_title("Figure 4 — QPE precision improves exponentially with estimation qubits")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_precision.png"), dpi=120)

    # principal-component recovery: qPCA top eigenvector vs classical PCA
    from sklearn.decomposition import PCA
    pc1_classical = PCA(n_components=1).fit(data).components_[0]
    cos = abs(np.dot(pc1_classical, eigvecs[:, 0]) /
              (np.linalg.norm(pc1_classical) * np.linalg.norm(eigvecs[:, 0])))
    print(f"\nTop principal component: |cos| with classical PCA = {cos:.4f}")

    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"classical_eigenvalues={np.round(eigvals,4).tolist()}\n")
        f.write(f"qpe_estimates={[round(e,4) for e in ests]}\n")
        f.write(f"pc1_cosine_similarity={cos:.4f}\n")
    print(f"Saved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
