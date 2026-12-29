"""
using linear regression and L1 reg to rediscover pendulum dynamics from noisy data

true physics: second derivative of theta with respect to time = -g/L * sin(theta)

We'll give multiple possible terms (theta, sin(theta), etc) and see if it can
find the appropriate terms needed

we pretend that we do not know the equation and see if the computer can work it out

Here we are using experimental data from a home made pendulum to train the model

The actual formula is -(g/L) * sin(theta) = d^2theta/dt^2

At small angles, the taylor series approimation of sin(theta) ~ theta becomes useful
and we are going to see if the model favors theta for smaller angles

The model can be concidered succesful if it isolates only the sin(theta) term and 
the weight assigned is within 5% of -9.8 (concidering length of pendulum to be one)

We use linear regression using gradient descent along with L1 regularization + soft thresholding
to isolate which weights matter adn whihc don't (drop any terms that don't). Then use 
debiasing to calculate the final value fro the weigths the model kept

Finally, results are plotted in heat maps (if it isolates only sin(theta), if it 
isolates only theta, and the difference between an only sin(theta) model 
and an only theta model))

Only numpy is used (no black box libraries)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Part 1: simulating real world data
G_true = 9.81 #gravity
L_true = 0.45 #length of pendulum in meters

AMPLITUDES = [0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 2.8]   # largest release angle (rad)
#NOISES     = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]  # noise std dev
LAMBDAS    = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
TRIALS     = 10

SIN, THETA = 2, 0 #what clumns they are gonna be

TERMS = ["theta", "omega", "sin(theta)", "cos(theta)", "theta^2",
         "theta^3", "omega^2", "theta*omega", "sin(theta)*omega"] # library for sparse reg

rng = np.random.default_rng(seed=0) # create random num generator

def true_accel(theta):
    """compute true acceleration of true pendulum given angle theta"""
    return -(G_true/L_true) * np.sin(theta) #derived equation, see pictures of hand written derivation




def make_data(rows):
    # The CSV already has the angle and its two time derivatives.
    th = rows["theta_rad"]       # angle in radians
    om = rows["omega_rad_s"]     # angular velocity in radians/second
    al = rows["alpha_rad_s2"]    # angular acceleration in radians/second^2

    s = np.sin(th)
    X = np.column_stack([th, om, s, np.cos(th), th**2, th**3, om**2, th*om, s*om])
    return X, al



def soft_threshold(z, t):
    # shrink towards zero, and if it comes really near, set it to zero
    return np.sign(z)*np.maximum(np.abs(z) - t, 0.0) # if the abselute value os t away from 0, set to 0

def train(X, y, lam, num_iters=400000, tol=1e-15):
    """
    train a linear regression model with L1 regularization (Lasso)
    X is the input data, y is the target, lam is the regularization strength
    """

    n, d = X.shape
    XtX = X.T @ X/n # measures how the columns relate to eachother
    Xty = X.T @ y/n # measures how the columns relate to the target

    # how much to step down by for soft thresholding and learning rate
    step = 1.0 / np.linalg.eigvalsh(XtX).max() # step size for gradient descent, based on the largest eigenvalue of XtX (how sharply the landscape cuves at it steepest)

    w, v, t = np.zeros(d), np.zeros(d), 1.0

    for _ in range(num_iters):
        w_new = soft_threshold(v - step*(XtX @ v - Xty), lam*step)
        if (v - w_new) @ (w_new - w) > 0:      # momentum overshot: reset it --> pointing wrong way
            t = 1.0
        t_new = (1 + np.sqrt(1 + 4*t*t)) / 2 # grow momentum as you continue learning
        v = w_new + (t - 1)/t_new * (w_new - w) # look ahead of current weight in direeccion we are moving
        done = np.max(np.abs(w_new - w)) < tol # if weight barely moved this iteratin, end
        w, t = w_new, t_new
        if done:
            break
    return w

def to_og_units(w_std, x_mean, x_std, y_mean): # this isn't used anywhere; I upgraded to debiasing
    w = w_std / x_std
    b = y_mean - x_mean @ w
    return w, b

def debias(X, y, keep):
    # take the wieghts the initial gradient decent found as important and recalculate the actual value
    # that way removes the chnages made by L1 regularization and lstsq calculates the value for whihc the cost func has slop of zero (converges)
    w = np.zeros(X.shape[1]) # columns
    b = y.mean() 
    if keep.any():
        A = np.column_stack([X[:, keep], np.ones(len(y))]) # all rows but only the columns that have values marked true, lasst column for bias
        sol, *_ = np.linalg.lstsq(A, y, rcond=None) #least squares no penalty this time thoug, unused terms already gone
        w[keep] = sol[:-1] # all numbers but the last one whihc is the bias
        b = sol[-1]
    return w, b


def discover(X, y): 
    
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()

    models = []
    for lam in LAMBDAS:
        keep = np.abs(train(Xs, ys, lam)) > 1e-8
        w, b = debias(X, y, keep)

        # Calculate error using training data
        error = np.sqrt(np.mean((X @ w + b - y) ** 2))

        models.append((keep.sum(), error, w, b, lam))

    best = min(m[1] for m in models) # find the one wit the least error

    good = [m for m in models if m[1] <= 1.02*best]

    count, error, w, b, lam = min(
        good, key=lambda m: (m[0], m[1]) # first least terms, then least error
    )

    return w, b, lam, error
    


def theta_penalty(X, y):
    """How much worse (in %) is theta alone than sin(theta) alone on new data?
    Near 0% means the data can barely tell the two laws apart --> taylor series approx works."""
    
    errors = []

    for column in (SIN, THETA):
        keep = np.arange(X.shape[1]) == column
        w, b = debias(X, y, keep)

        errors.append(
            np.sqrt(np.mean((X @ w + b - y) ** 2))
        )

    return 100 * (errors[1] / errors[0] - 1)



def found(w, column):
    """Is this the ONLY term, with a coefficient within 5% of -g/L?"""
    only = list(np.flatnonzero(w)) == [column] #boolean
    return only and abs(w[column] + G_true/L_true) < 0.05*G_true/L_true #boolean



def main():
    csv_path = Path(__file__).with_name("pendulum_trials.csv")
    data = np.genfromtxt(csv_path, delimiter=",", names=True, encoding="utf-8-sig")

    # Group by release. Keep every frame, including those marked use_for_fit = 0.
    # The original file is in time order, so the first theta is the release angle.
    trials = np.unique(data["trial_id"]).astype(int)
    angles = []
    exact, taylor, penalty = [], [], []

    for trial in trials:
        rows = data[data["trial_id"] == trial]
        angle = abs(rows["theta_rad"][0])
        angles.append(angle)

        X, y = make_data(rows)
        w, b, lam, error = discover(X, y)

        print(f"\nTrial {trial}  |  release angle = {angle:.3f} rad  |  {len(y)} training rows")
        print(f"  lambda = {lam:g}  |  training RMSE = {error:.6f} rad/s^2")
        print("  Selected coefficients (all omitted terms are zero)")
        for name, weight in zip(TERMS, w):
            if weight != 0:
                print(f"    {name:18s} {weight:+.9f}")
        print(f"    {'intercept':18s} {b:+.9f}")

        exact.append(found(w, SIN))
        taylor.append(found(w, THETA))
        penalty.append(theta_penalty(X, y))

    # One row per heatmap since the video has no controlled noise axis.
    # Sort by release angle for the plots. The printout stays in trial order.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nInstall Matplotlib if you also want the heatmaps.")
        return

    order = np.argsort(angles)
    labels = [f"{angles[j]:.3f}\nTrial {trials[j]}" for j in order]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), constrained_layout=True)
    panels = [
        (exact, "Only sin(theta), coefficient within 5% of -g/L"),
        (taylor, "Only theta, coefficient within 5% of -g/L"),
       (penalty, "Change in training RMSE when theta replaces sin(theta)"),
    ]
    for i, (grid, title) in enumerate(panels):
        values = np.array(grid)[order]
        if i < 2:
            ax_min, ax_max, cmap = 0, 1, "viridis"
            text = ["Yes" if value else "No" for value in values]
        else:
            top = max(1.0, np.nanmax(np.abs(values)))
            ax_min, ax_max, cmap = -top, top, "RdBu"
            text = [f"{value:+.2f}%" for value in values]

        ax = axes[i]
        im = ax.imshow(values[None, :], vmin=ax_min, vmax=ax_max, cmap=cmap, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(trials)), labels)
        ax.set_yticks([])
        for j, value in enumerate(values):
            r, g, blue, _ = im.cmap(im.norm(float(value)))
            color = "black" if 0.299*r + 0.587*g + 0.114*blue > 0.55 else "white"
            ax.text(j, 0, text[j], ha="center", va="center", color=color, fontsize=12)

    axes[-1].set_xlabel("Absolute release angle (rad)")
    out_path = Path(__file__).with_name("pendulum_training_heatmaps.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved {out_path.name}")
    plt.show()


if __name__ == "__main__":
    main()