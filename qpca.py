"""
qpca.py — Quantum Principal Component Analysis
===============================================

Quantum PCA (Lloyd, Mohseni & Rebentrost, 2014) reads the principal components
of a dataset as the eigenvalues/eigenvectors of a *density matrix*.

The recipe:
  1. Build the data covariance matrix C and normalize it to a density matrix
        rho = C / Tr(C).
     Its eigenvalues are the (normalized) principal-component variances, and its
     eigenvectors are the principal component directions.
  2. Apply quantum phase estimation (QPE) to the unitary
        U = exp(2*pi*i * rho),
     whose eigen-phases are exactly the eigenvalues of rho (each in [0,1)).
  3. Feeding an eigenvector, QPE outputs its eigenvalue. Feeding the *mixed
     state rho itself*, QPE outputs each eigenvalue with probability equal to
     that eigenvalue — so the dominant principal components appear as the
     tallest peaks. That is the qPCA spectrum.

On real hardware the unitary exp(-i*rho*t) is produced by *density-matrix
exponentiation*, which consumes copies of rho and gives qPCA its potential
exponential speedup. Here, on a simulator, we build the exponential directly to
study the phase-estimation readout faithfully.
"""

import numpy as np
from scipy.linalg import expm
import pennylane as qml


def data_to_density(data):
    """Covariance matrix of (samples x features) data -> density matrix rho."""
    C = np.cov(data, rowvar=False)
    rho = C / np.trace(C)
    return rho


def run_qpe(rho, n_est, prep):
    """Quantum phase estimation of U = exp(2πi rho).

    prep(sys_wires) prepares the system register (an eigenvector, or rho itself).
    Returns the probability distribution over the n_est-bit phase register.
    """
    d = rho.shape[0]
    n_sys = int(np.log2(d))
    sys = list(range(n_sys))
    est = list(range(n_sys, n_sys + n_est))
    U = expm(2j * np.pi * rho)
    dev = qml.device("default.mixed", wires=n_sys + n_est)

    @qml.qnode(dev)
    def circuit():
        prep(sys)
        qml.QuantumPhaseEstimation(qml.QubitUnitary(U, wires=sys), estimation_wires=est)
        return qml.probs(wires=est)

    return np.asarray(circuit())


def phase_axis(n_est):
    """The eigenvalue each phase-register outcome corresponds to: m / 2^n_est."""
    return np.arange(2 ** n_est) / 2 ** n_est


def estimate_eigenvalue(rho, n_est, eigenvector):
    """Feed one eigenvector; return the QPE-estimated eigenvalue (argmax phase)."""
    probs = run_qpe(rho, n_est, lambda w: qml.StatePrep(eigenvector, wires=w))
    return phase_axis(n_est)[int(np.argmax(probs))]


def spectrum_from_density(rho, n_est):
    """Feed rho itself; return (phase_axis, probs) — the weighted qPCA spectrum."""
    probs = run_qpe(rho, n_est, lambda w: qml.QubitDensityMatrix(rho, wires=w))
    return phase_axis(n_est), probs
