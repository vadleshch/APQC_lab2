"""
APQC, Завдання #2, профіль А, сценарій 2.1:
підпис Фіата–Шаміра на решітках без відбору з відкиданням.

    python scenario21.py          # експерименти (а)–(г): results/log.txt, results/results.json, графіки
    python scenario21.py test     # тести (K = 5000 прийнятих підписів із фіксованим зерном, nonce reuse)

Залежності: numpy, matplotlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import unittest
from dataclasses import dataclass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ======================================================================
# (а) Модель підпису
# ======================================================================

@dataclass(frozen=True)
class Params:
    n: int = 8
    m: int = 16
    q: int = 1009
    B: int = 20
    eta: int = 3

    @property
    def bound_plain(self) -> int:
        return self.B + self.eta

    @property
    def bound_rej(self) -> int:
        return self.B - self.eta

    @property
    def p_acc_theory(self) -> float:
        """((2(B−η)+1)/(2B+1))^n = (35/41)^8 ≈ 0.282."""
        return ((2 * (self.B - self.eta) + 1) / (2 * self.B + 1)) ** self.n


P = Params()  # параметри за замовчуванням


def H(w: np.ndarray, mu: bytes) -> int:
    """c = H(w, μ) ∈ {-1, +1}: молодший біт SHA-256."""
    data = np.asarray(w, dtype="<i8").tobytes() + b"|" + mu
    return 1 if hashlib.sha256(data).digest()[0] & 1 else -1


def keygen(p: Params, rng: np.random.Generator):
    A = rng.integers(0, p.q, size=(p.m, p.n), dtype=np.int64)
    s = rng.integers(-p.eta, p.eta + 1, size=p.n, dtype=np.int64)
    t = (A @ s) % p.q
    return (A, t), s


def sign(p: Params, pk, s, mu: bytes, rng: np.random.Generator,
         rejection: bool = False, y: np.ndarray | None = None,
         max_tries: int = 100_000):
    """
    Повертає (z, c, tries, rejected), де rejected — список (z, c) відкинутих спроб.
    Якщо задано фіксовану маску y (для атаки nonce reuse), вона використовується як є.
    """
    A, _ = pk
    rejected = []
    for tries in range(1, max_tries + 1):
        yy = (rng.integers(-p.B, p.B + 1, size=p.n, dtype=np.int64)
              if y is None else np.asarray(y, dtype=np.int64))
        w = (A @ yy) % p.q
        c = H(w, mu)
        z = yy + c * s
        if not rejection or np.max(np.abs(z)) <= p.bound_rej:
            return z, c, tries, rejected
        rejected.append((z, c))
    raise RuntimeError("перевищено max_tries")


def verify(p: Params, pk, mu: bytes, z: np.ndarray, c: int,
           rejection: bool = False) -> bool:
    A, t = pk
    bound = p.bound_rej if rejection else p.bound_plain
    if np.max(np.abs(z)) > bound:
        return False
    w = (A @ z - c * t) % p.q
    return H(w, mu) == c


def msg(tag: str, i: int) -> bytes:
    return f"{tag}-{i}".encode()


def collect_signatures(p: Params, pk, s, K: int, rng, rejection=False, tag="m"):
    """
    K прийнятих підписів на різних повідомленнях.
    Повертає Z (K×n), C (K,), кількість спроб, а також Z_all, C_all — усі спроби, включно з відкинутими.
    """
    Z = np.empty((K, p.n), dtype=np.int64)
    C = np.empty(K, dtype=np.int64)
    Z_all, C_all, attempts = [], [], 0
    for k in range(K):
        z, c, tries, rej = sign(p, pk, s, msg(tag, k), rng, rejection=rejection)
        Z[k], C[k] = z, c
        attempts += tries
        for zr, cr in rej:
            Z_all.append(zr); C_all.append(cr)
        Z_all.append(z); C_all.append(c)
    return Z, C, attempts, np.array(Z_all), np.array(C_all)


# ======================================================================
# (б), (г) Оцінювачі, nonce reuse, теорія
# ======================================================================

def round_half_up(x) -> np.ndarray:
    """⌊x⌉ = ⌊x + 1/2⌋."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5).astype(np.int64)


def est_mean(Z: np.ndarray, C: np.ndarray) -> np.ndarray:
    """ŝ_mean = ⌊(1/K) Σ c^(k) z^(k)⌉."""
    return round_half_up((C[:, None] * Z).mean(axis=0))


def est_mid(Z: np.ndarray, C: np.ndarray) -> np.ndarray:
    """ŝ_mid,j = ⌊(max_k c z_j + min_k c z_j) / 2⌉."""
    X = C[:, None] * Z
    return round_half_up((X.max(axis=0) + X.min(axis=0)) / 2)


def nonce_reuse_recover(z1, c1, z2, c2) -> np.ndarray:
    """z1 − z2 = (c1 − c2) s = ±2 s  ⇒  s = (z1 − z2)/(c1 − c2), c1 ≠ c2."""
    if c1 == c2:
        raise ValueError("c1 == c2: z1 == z2, витоку немає")
    d = np.asarray(z1, dtype=np.int64) - np.asarray(z2, dtype=np.int64)
    return d // (c1 - c2)


# Теорія без відбору: c·z_j = s_j + c·y_j, де c·y_j ~ U{-B..B}.

def theory_mean(K: int, B: int) -> float:
    """P(|N(0, σ²/K)| < 1/2), σ² = B(B+1)/3 (наближення ЦГТ)."""
    sigma = math.sqrt(B * (B + 1) / 3)
    return math.erf(0.5 / (sigma / math.sqrt(K)) / math.sqrt(2))


def theory_mid(K: int, B: int) -> float:
    """Точна ймовірність: координату відновлено, якщо max + min ∈ {-1, 0}
    для K незалежних рівномірних величин на {-B..B}."""
    N = 2 * B + 1

    def G(a, b):  # P(усі K значень ∈ [b, a])
        return ((a - b + 1) / N) ** K if a >= b else 0.0

    total = 0.0
    for a in range(-B, B + 1):
        for b in range(-B, a + 1):
            if a + b in (-1, 0):
                total += G(a, b) - G(a - 1, b) - G(a, b + 1) + G(a - 1, b + 1)
    return total


# ======================================================================
# Експерименти
# ======================================================================

OUT = "results"
K_LIST = [50, 100, 250, 500, 1500, 3000]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.f.write(s + "\n"); self.f.flush()


def part_a(log, seed):
    log("\n=== (а) Модель підпису ===")
    log(f"Параметри: n={P.n}, m={P.m}, q={P.q}, B={P.B}, η={P.eta}")
    rng = np.random.default_rng(seed)
    pk, s = keygen(P, rng)
    ok_plain = sum(verify(P, pk, msg("a", i), *sign(P, pk, s, msg("a", i), rng)[:2]) for i in range(500))
    ok_rej = sum(verify(P, pk, msg("b", i), *sign(P, pk, s, msg("b", i), rng, rejection=True)[:2], rejection=True)
                 for i in range(500))
    log(f"Чесні підписи без відбору проходять перевірку: {ok_plain}/500")
    log(f"Чесні підписи з відбором (||z||∞ ≤ {P.bound_rej}) проходять: {ok_rej}/500")
    return {"verify_plain": ok_plain, "verify_rej": ok_rej}


def part_b(log, seed, trials):
    log("\n=== (б) Статистична атака без відбору з відкиданням ===")
    log(f"Ключів на кожне K: {trials}")
    rng = np.random.default_rng(seed)
    rows = []
    log(f"{'K':>6} | {'mean: частка':>12} {'теорія':>7} {'весь s':>7} | {'mid: частка':>11} {'теорія':>7} {'весь s':>7}")
    for K in K_LIST:
        fm, fx, fullm, fullx = [], [], 0, 0
        for t in range(trials):
            pk, s = keygen(P, rng)
            Z, C, *_ = collect_signatures(P, pk, s, K, rng, tag=f"b{K}-{t}")
            sm, sx = est_mean(Z, C), est_mid(Z, C)
            fm.append(np.mean(sm == s)); fx.append(np.mean(sx == s))
            fullm += np.array_equal(sm, s); fullx += np.array_equal(sx, s)
        row = {"K": K, "mean_frac": float(np.mean(fm)), "mean_theory": theory_mean(K, P.B),
               "mean_full_recovery": fullm / trials,
               "mid_frac": float(np.mean(fx)), "mid_theory": theory_mid(K, P.B),
               "mid_full_recovery": fullx / trials}
        rows.append(row)
        log(f"{K:>6} | {row['mean_frac']:>12.3f} {row['mean_theory']:>7.3f} {row['mean_full_recovery']:>7.2f} | "
            f"{row['mid_frac']:>11.3f} {row['mid_theory']:>7.3f} {row['mid_full_recovery']:>7.2f}")
    log("('частка' — середня частка правильних координат; 'весь s' — частка ключів, де s відновлено повністю)")

    K = [r["K"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(K, [r["mean_frac"] for r in rows], "o-", label="$\\hat s_{mean}$ (експеримент)")
    ax.plot(K, [r["mean_theory"] for r in rows], "--", color="C0", alpha=0.6, label="$\\hat s_{mean}$ (теорія)")
    ax.plot(K, [r["mid_frac"] for r in rows], "s-", label="$\\hat s_{mid}$ (експеримент)")
    ax.plot(K, [r["mid_theory"] for r in rows], "--", color="C1", alpha=0.6, label="$\\hat s_{mid}$ (теорія)")
    ax.set_xscale("log")
    ax.set_xlabel("K (кількість підписів)")
    ax.set_ylabel("частка правильно відновлених координат s")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Відновлення секрету без відбору з відкиданням")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recovery_vs_K.png"), dpi=130)
    plt.close(fig)
    return rows


def part_c(log, seed, K_acc):
    log("\n=== (в) Відбір з відкиданням ===")
    rng = np.random.default_rng(seed)
    pk, s = keygen(P, rng)
    Z, C, attempts, Z_all, C_all = collect_signatures(P, pk, s, K_acc, rng, rejection=True, tag="c")
    p_emp = K_acc / attempts
    se = np.sqrt(p_emp * (1 - p_emp) / attempts)
    log(f"Секрет s = {s.tolist()}")
    log(f"Прийнято {K_acc} підписів за {attempts} спроб")
    log(f"Емпірична частка прийнятих: {p_emp:.4f} ± {1.96*se:.4f} (95% ДІ); теорія (35/41)^8 = {P.p_acc_theory:.4f}")

    sm, sx = est_mean(Z, C), est_mid(Z, C)
    log(f"Після відбору: ŝ_mean = {sm.tolist()}, ŝ_mid = {sx.tolist()}")
    sm_all, sx_all = est_mean(Z_all, C_all), est_mid(Z_all, C_all)
    log(f"Ті самі спроби без відбору: ŝ_mean = {sm_all.tolist()}, ŝ_mid = {sx_all.tolist()}")

    X, X_all = C[:, None] * Z, C_all[:, None] * Z_all
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    bins = np.arange(-P.bound_plain - 0.5, P.bound_plain + 1.5)
    for j, ax in enumerate(axes.flat):
        ax.hist(X_all[:, j], bins=bins, density=True, alpha=0.55, label="до відбору")
        ax.hist(X[:, j], bins=bins, density=True, alpha=0.55, label="після відбору")
        ax.axvline(s[j], color="red", ls="--", lw=1.2, label="$s_j$")
        ax.set_title(f"j={j}, $s_j$={s[j]}")
        ax.set_xlabel("$c^{(k)} z^{(k)}_j$")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Розподіл $c z_j$ до і після відбору з відкиданням (K={K_acc} прийнятих)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "histograms_rejection.png"), dpi=130)
    plt.close(fig)

    return {"s": s.tolist(), "accepted": K_acc, "attempts": attempts, "p_acc_empirical": p_emp,
            "p_acc_theory": P.p_acc_theory, "s_hat_mean_after": sm.tolist(), "s_hat_mid_after": sx.tolist(),
            "s_hat_mean_before": sm_all.tolist(), "s_hat_mid_before": sx_all.tolist()}


def part_d(log, seed, keys):
    log("\n=== (г) Повторне використання маски (nonce reuse) ===")
    rng = np.random.default_rng(seed)
    ok = 0
    for t in range(keys):
        pk, s = keygen(P, rng)
        y = rng.integers(-P.B, P.B + 1, size=P.n)
        z1, c1, *_ = sign(P, pk, s, msg(f"d{t}", 0), rng, y=y)
        i = 1
        while True:  # друге повідомлення з c2 ≠ c1
            z2, c2, *_ = sign(P, pk, s, msg(f"d{t}", i), rng, y=y)
            if c2 != c1:
                break
            i += 1
        ok += np.array_equal(nonce_reuse_recover(z1, c1, z2, c2), s)
    log(f"Ключів: {keys}; s відновлено точно з двох підписів: {ok}/{keys}")
    return {"keys": keys, "recovered": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    log = Tee(os.path.join(OUT, "log.txt"))
    log(f"Python {sys.version.split()[0]}, numpy {np.__version__}, seed={args.seed}")
    results = {"seed": args.seed}
    results["a"] = part_a(log, args.seed)
    results["b"] = part_b(log, args.seed + 1, 50)
    results["c"] = part_c(log, args.seed + 2, 5000)
    results["d"] = part_d(log, args.seed + 4, 1000)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    log(f"\nГотово. Графіки: {OUT}/recovery_vs_K.png, {OUT}/histograms_rejection.png")




# ======================================================================
# Тести
# ======================================================================

SEED = 12345


class TestScheme(unittest.TestCase):
    def test_honest_signatures_verify(self):
        rng = np.random.default_rng(SEED)
        pk, s = keygen(P, rng)
        for i in range(200):
            z, c, *_ = sign(P, pk, s, msg("t", i), rng)
            self.assertTrue(verify(P, pk, msg("t", i), z, c))
            z, c, *_ = sign(P, pk, s, msg("r", i), rng, rejection=True)
            self.assertTrue(verify(P, pk, msg("r", i), z, c, rejection=True))


class TestRejectionSampling(unittest.TestCase):
    """K = 5000 прийнятих підписів із фіксованим зерном."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(SEED)
        while True:  # ключ із ≥ 6 ненульовими координатами, щоб нулі s не маскували результат
            pk, s = keygen(P, rng)
            if (s != 0).sum() >= 6:
                break
        cls.s = s
        cls.Z, cls.C, cls.attempts, *_ = collect_signatures(P, pk, s, 5000, rng, rejection=True, tag="rs")

    def test_acceptance_rate(self):
        p = 5000 / self.attempts
        se = np.sqrt(P.p_acc_theory * (1 - P.p_acc_theory) / self.attempts)
        self.assertLess(abs(p - P.p_acc_theory), 4 * se)

    def test_estimators_converge_to_zero(self):
        self.assertTrue(np.all(est_mean(self.Z, self.C) == 0))
        self.assertTrue(np.all(est_mid(self.Z, self.C) == 0))

    def test_estimators_do_not_reveal_s(self):
        for est in (est_mean, est_mid):
            correct = int((est(self.Z, self.C) == self.s).sum())
            self.assertEqual(correct, int((self.s == 0).sum()))


class TestNonceReuse(unittest.TestCase):
    def test_recovery(self):
        rng = np.random.default_rng(SEED)
        for t in range(100):
            pk, s = keygen(P, rng)
            y = rng.integers(-P.B, P.B + 1, size=P.n)
            z1, c1, *_ = sign(P, pk, s, msg("n", 0), rng, y=y)
            i = 1
            while True:
                z2, c2, *_ = sign(P, pk, s, msg("n", i), rng, y=y)
                if c2 != c1:
                    break
                i += 1
            self.assertTrue(np.array_equal(nonce_reuse_recover(z1, c1, z2, c2), s))




if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        unittest.main(argv=[sys.argv[0], "-v"])
    else:
        main()

