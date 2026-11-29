    #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа: Perceptron и MLPClassifier (scikit-learn).

Запуск:
  python lab_nn.py --data my.csv --target class            # свой CSV
  python lab_nn.py --data train.csv --test test.csv --target y   # если выборка уже разделена
  python lab_nn.py --builtin wine                          # демо на встроенном наборе
Результаты (графики, таблицы) складываются в папку --out (по умолчанию results/).
"""
import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Perceptron
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# --------------------------------------------------------------------------
# 1. Загрузка данных
# --------------------------------------------------------------------------
def load_data(args):
    """Возвращает X (DataFrame), y (ndarray), и, если задан --test, маску тестовых строк."""
    if args.builtin:
        loader = {"wine": datasets.load_wine,
                  "breast_cancer": datasets.load_breast_cancer,
                  "iris": datasets.load_iris,
                  "digits": datasets.load_digits}[args.builtin]
        d = loader(as_frame=True)
        X, y = d.data, d.target.to_numpy()
        return X, y, None

    df = pd.read_csv(args.data, sep=args.sep)
    n_train_rows = len(df)
    if args.test:
        df = pd.concat([df, pd.read_csv(args.test, sep=args.sep)], ignore_index=True)
    target = args.target or df.columns[-1]
    is_test = np.arange(len(df)) >= n_train_rows if args.test else None
    keep = df[target].notna().to_numpy()   # строки без метки класса выбрасываем
    df = df[keep]
    if is_test is not None:
        is_test = is_test[keep]
    y = LabelEncoder().fit_transform(df[target])
    X = df.drop(columns=[target])
    # категориальные признаки -> one-hot (числовые остаются как есть)
    X = pd.get_dummies(X, drop_first=True).astype(float)
    return X, y, is_test


# --------------------------------------------------------------------------
# 2. Разделение выборки и масштабирование
# --------------------------------------------------------------------------
def split_and_scale(X, y, is_test, seed):
    X = X.to_numpy()
    if is_test is not None:  # тест уже задан набором данных
        X_tmp, y_tmp = X[~is_test], y[~is_test]
        X_te, y_te = X[is_test], y[is_test]
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    else:  # 60% train / 20% validation / 20% test
        X_tmp, X_te, y_tmp, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    # Пропуски -> медиана, масштабирование -> StandardScaler.
    # ВАЖНО: параметры (медиана, mean, std) считаются ТОЛЬКО по train.
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sc = StandardScaler().fit(imp.transform(X_tr))
    f = lambda A: sc.transform(imp.transform(A))
    return f(X_tr), f(X_va), f(X_te), y_tr, y_va, y_te


# --------------------------------------------------------------------------
# 3. Вспомогательное: оценка конфигурации (среднее по нескольким seed)
# --------------------------------------------------------------------------
def evaluate(make_model, data, seeds):
    X_tr, X_va, _, y_tr, y_va, _ = data
    accs, t0 = [], time.time()
    for s in seeds:
        m = make_model(s).fit(X_tr, y_tr)
        accs.append(accuracy_score(y_va, m.predict(X_va)))
    return np.mean(accs), np.std(accs), (time.time() - t0) / len(seeds)


def savefig(name, out):
    plt.tight_layout()
    plt.savefig(os.path.join(out, name), dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# 4. Эксперименты с Perceptron
# --------------------------------------------------------------------------
def experiments_perceptron(data, seeds, out):
    etas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    alphas = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1]
    penalties = [None, "l2", "l1", "elasticnet"]
    rows = []
    for pen in penalties:
        for eta in etas:
            for a in (alphas if pen else [0.0]):
                mk = lambda s: Perceptron(penalty=pen, alpha=a if pen else 1e-4,
                                          eta0=eta, max_iter=1000, tol=1e-3,
                                          random_state=s)
                m, sd, t = evaluate(mk, data, seeds)
                rows.append(dict(penalty=str(pen), eta0=eta, alpha=a,
                                 val_acc=m, val_std=sd, time_s=t))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "perceptron_grid.csv"), index=False)

    # График 1: точность от eta0 для каждого penalty (лучшая alpha)
    plt.figure(figsize=(7, 4.5))
    for pen in df.penalty.unique():
        d = df[df.penalty == pen].groupby("eta0").val_acc.max()
        plt.plot(d.index, d.values, marker="o", label=f"penalty={pen}")
    plt.xscale("log"); plt.xlabel("eta0 (коэффициент обучения)")
    plt.ylabel("accuracy на validation")
    plt.title("Perceptron: влияние eta0"); plt.grid(alpha=.3); plt.legend()
    savefig("perceptron_eta0.png", out)

    # График 2: точность от alpha (l2) для разных eta0
    plt.figure(figsize=(7, 4.5))
    for eta in etas:
        d = df[(df.penalty == "l2") & (df.eta0 == eta)].sort_values("alpha")
        plt.plot(d.alpha, d.val_acc, marker="o", label=f"eta0={eta}")
    plt.xscale("log"); plt.xlabel("alpha (регуляризация, L2)")
    plt.ylabel("accuracy на validation")
    plt.title("Perceptron: влияние alpha"); plt.grid(alpha=.3); plt.legend(fontsize=8)
    savefig("perceptron_alpha.png", out)

    best = df.sort_values(["val_acc", "val_std"], ascending=[False, True]).iloc[0]
    return best, df


# --------------------------------------------------------------------------
# 5. Эксперименты с MLPClassifier
# --------------------------------------------------------------------------
def experiments_mlp(data, seeds, out, max_iter):
    solvers = ["sgd", "adam", "lbfgs"]
    lrs = [1e-4, 1e-3, 1e-2, 1e-1]
    alphas = [1e-6, 1e-4, 1e-2, 1e-1, 1.0]
    rows = []
    for solver in solvers:
        for lr in (lrs if solver != "lbfgs" else [np.nan]):  # у lbfgs lr не используется
            for a in alphas:
                kw = {} if solver == "lbfgs" else {"learning_rate_init": lr}
                mk = lambda s: MLPClassifier(hidden_layer_sizes=(64,), activation="relu",
                                             solver=solver, alpha=a, max_iter=max_iter,
                                             random_state=s, **kw)
                m, sd, t = evaluate(mk, data, seeds)
                rows.append(dict(solver=solver, lr=lr, alpha=a,
                                 val_acc=m, val_std=sd, time_s=t))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "mlp_grid.csv"), index=False)

    # График 1: accuracy от lr, по солверам (лучшая alpha)
    plt.figure(figsize=(7, 4.5))
    for solver in ["sgd", "adam"]:
        d = df[df.solver == solver].groupby("lr").val_acc.max()
        plt.plot(d.index, d.values, marker="o", label=solver)
    lb = df[df.solver == "lbfgs"].val_acc.max()
    plt.axhline(lb, color="gray", ls="--", label="lbfgs (lr не используется)")
    plt.xscale("log"); plt.xlabel("learning_rate_init"); plt.ylabel("accuracy на validation")
    plt.title("MLP: влияние коэффициента обучения"); plt.grid(alpha=.3); plt.legend()
    savefig("mlp_lr.png", out)

    # График 2: accuracy от alpha, по солверам (лучший lr)
    plt.figure(figsize=(7, 4.5))
    for solver in solvers:
        d = df[df.solver == solver].groupby("alpha").val_acc.max()
        plt.plot(d.index, d.values, marker="o", label=solver)
    plt.xscale("log"); plt.xlabel("alpha (L2-регуляризация)"); plt.ylabel("accuracy на validation")
    plt.title("MLP: влияние параметра регуляризации"); plt.grid(alpha=.3); plt.legend()
    savefig("mlp_alpha.png", out)

    # График 3: тепловые карты lr x alpha для sgd и adam
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, solver in zip(axes, ["sgd", "adam"]):
        p = df[df.solver == solver].pivot(index="alpha", columns="lr", values="val_acc")
        im = ax.imshow(p.values, aspect="auto", origin="lower", vmin=p.values.min(), vmax=1)
        ax.set_xticks(range(len(p.columns))); ax.set_xticklabels([f"{c:g}" for c in p.columns])
        ax.set_yticks(range(len(p.index))); ax.set_yticklabels([f"{c:g}" for c in p.index])
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.values[i, j]:.3f}", ha="center", va="center",
                        color="w", fontsize=7)
        ax.set_xlabel("learning_rate_init"); ax.set_ylabel("alpha"); ax.set_title(solver)
    savefig("mlp_heatmaps.png", out)

    best = df.sort_values(["val_acc", "val_std"], ascending=[False, True]).iloc[0]

    # Дополнительно: архитектура и функция активации при найденных лучших solver/lr/alpha
    arch_rows = []
    for hl in [(16,), (64,), (128,), (64, 32), (128, 64)]:
        for act in ["relu", "tanh", "logistic"]:
            kw = {} if best.solver == "lbfgs" else {"learning_rate_init": best.lr}
            mk = lambda s: MLPClassifier(hidden_layer_sizes=hl, activation=act,
                                         solver=best.solver, alpha=best.alpha,
                                         max_iter=max_iter, random_state=s, **kw)
            m, sd, t = evaluate(mk, data, seeds)
            arch_rows.append(dict(hidden=str(hl), activation=act, val_acc=m, val_std=sd))
    adf = pd.DataFrame(arch_rows)
    adf.to_csv(os.path.join(out, "mlp_arch.csv"), index=False)
    abest = adf.sort_values(["val_acc", "val_std"], ascending=[False, True]).iloc[0]
    return best, df, abest, adf


def plot_loss_curves(data, best, out, max_iter):
    """Кривые функции потерь для sgd/adam при лучших alpha и lr."""
    X_tr, _, _, y_tr, _, _ = data
    plt.figure(figsize=(7, 4.5))
    for solver in ["sgd", "adam"]:
        lr = best.lr if best.solver == solver else 1e-2
        m = MLPClassifier(hidden_layer_sizes=(64,), solver=solver, learning_rate_init=lr,
                          alpha=best.alpha, max_iter=max_iter, random_state=0).fit(X_tr, y_tr)
        plt.plot(m.loss_curve_, label=f"{solver}, lr={lr:g}")
    plt.xlabel("эпоха"); plt.ylabel("loss (train)"); plt.yscale("log")
    plt.title("MLP: кривые обучения"); plt.grid(alpha=.3); plt.legend()
    savefig("mlp_loss_curves.png", out)


# --------------------------------------------------------------------------
# 6. Основная программа
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--test"); ap.add_argument("--target")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--builtin", choices=["wine", "breast_cancer", "iris", "digits"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-seeds", type=int, default=3, help="сколько запусков усреднять")
    ap.add_argument("--max-iter", type=int, default=500)
    args = ap.parse_args()
    if not args.data and not args.builtin:
        ap.error("нужно указать --data или --builtin")
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.n_seeds))

    X, y, is_test = load_data(args)
    print(f"Объекты: {X.shape[0]}, признаки: {X.shape[1]}, классы: {np.unique(y).size}")
    print("Баланс классов:", dict(zip(*np.unique(y, return_counts=True))))

    data = split_and_scale(X, y, is_test, args.seed)
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    print(f"train/val/test = {len(y_tr)}/{len(y_va)}/{len(y_te)}")

    # --- базовые модели (параметры по умолчанию) ---
    print("\n=== Базовые модели (по умолчанию) ===")
    base_p = Perceptron(random_state=0).fit(X_tr, y_tr)
    base_m = MLPClassifier(max_iter=args.max_iter, random_state=0).fit(X_tr, y_tr)
    for name, m in [("Perceptron", base_p), ("MLPClassifier", base_m)]:
        print(f"{name:14s} train={m.score(X_tr, y_tr):.4f} val={m.score(X_va, y_va):.4f} "
              f"test={m.score(X_te, y_te):.4f}")

    # --- эксперименты ---
    print("\n=== Эксперименты: Perceptron ===")
    bp, _ = experiments_perceptron(data, seeds, args.out)
    print(bp.to_string())

    print("\n=== Эксперименты: MLPClassifier ===")
    bm, mdf, ba, _ = experiments_mlp(data, seeds, args.out, args.max_iter)
    print("Лучшая (solver, lr, alpha):\n", bm.to_string())
    print("Лучшая архитектура/активация:\n", ba.to_string())
    plot_loss_curves(data, bm, args.out, args.max_iter)

    # --- финальные модели с лучшими параметрами, оценка на ТЕСТЕ (один раз!) ---
    print("\n=== Финальная проверка на тестовой выборке ===")
    pen = None if bp.penalty == "None" else bp.penalty
    final_p = Perceptron(penalty=pen, alpha=bp.alpha if pen else 1e-4, eta0=bp.eta0,
                         max_iter=1000, random_state=0).fit(X_tr, y_tr)
    kw = {} if bm.solver == "lbfgs" else {"learning_rate_init": bm.lr}
    hl = eval(ba.hidden)
    final_m = MLPClassifier(hidden_layer_sizes=hl, activation=ba.activation, solver=bm.solver,
                            alpha=bm.alpha, max_iter=args.max_iter, random_state=0, **kw
                            ).fit(X_tr, y_tr)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, m) in zip(axes, [("Perceptron", final_p), ("MLPClassifier", final_m)]):
        pred = m.predict(X_te)
        print(f"\n{name}: test accuracy = {accuracy_score(y_te, pred):.4f}")
        print(classification_report(y_te, pred, zero_division=0))
        ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False)
        ax.set_title(f"{name}  acc={accuracy_score(y_te, pred):.3f}")
    savefig("confusion_matrices.png", args.out)
    print(f"\nГрафики и таблицы сохранены в: {args.out}/")


if __name__ == "__main__":
    main()
