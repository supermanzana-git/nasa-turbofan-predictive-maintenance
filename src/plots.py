# ============================================================
# Plotting functions for FD002 NASA Turbofan project
# ============================================================

import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Save confusion matrix plot
# ------------------------------------------------------------

def save_confusion_matrix(cm, output_path):
    """
    Save confusion matrix as PNG.
    """

    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm)

    ax.set_title("Confusion Matrix - Best Model")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Healthy", "Critical"])
    ax.set_yticklabels(["Healthy", "Critical"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(im)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ------------------------------------------------------------
# Save cost-benefit curve
# ------------------------------------------------------------

def save_cost_benefit_curve(cost_df, output_path):
    """
    Save total cost versus decision threshold plot.
    """

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        cost_df["threshold"],
        cost_df["total_cost"]
    )

    ax.set_title("Cost-Benefit Analysis by Threshold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Total Expected Cost")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()