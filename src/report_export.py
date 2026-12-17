"""PDF and CSV report export utilities for the Six-Model Evaluation Laboratory."""

from __future__ import annotations

import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


def generate_comparison_pdf_bytes(lab_result: dict[str, Any], dataset_label: str = "Uploaded Dataset") -> bytes:
    """Generate a multi-page PDF evaluation report with tables, metrics chart, ROC curves, and confusion matrices."""
    buf = io.BytesIO()
    summary_df = lab_result["summary_df"]
    rec = lab_result["recommendation"]
    roc_curves = lab_result["roc_curves"]
    cms = lab_result["confusion_matrices"]
    class_names = lab_result["class_names"]

    with PdfPages(buf) as pdf:
        # Page 1: Executive Summary & Model Comparison Table
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.axis("off")

        ax.text(0.0, 0.95, "FloodSense AI — Six-Model Evaluation Laboratory Report", fontsize=17, fontweight="bold", color="#0F172A")
        ax.text(
            0.0,
            0.90,
            f"Dataset: {dataset_label} | Split: {lab_result['split_method']} (Train={lab_result['train_size']}, Test={lab_result['test_size']})",
            fontsize=10.5,
            color="#334155",
        )
        ax.text(
            0.0,
            0.84,
            f"Recommended Best Model (Held-Out Test Generalization): {rec['best_model']}\n"
            f"Test F1-Score: {rec['test_f1']} | Test Recall: {rec['test_recall']} | Test Accuracy: {rec['test_accuracy']} | "
            f"ROC-AUC: {rec['test_roc_auc']}\n"
            f"Note: Selection prioritizes held-out test metrics and train-test generalization gap, never training accuracy alone.",
            fontsize=10,
            color="#065F46",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ECFDF5", edgecolor="#10B981"),
        )

        # Render comparison table
        disp_cols = ["Model", "Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Train Time (s)", "Pred Time (ms)"]
        tbl_df = summary_df[[c for c in disp_cols if c in summary_df.columns]].fillna("—")
        table = ax.table(
            cellText=tbl_df.values.tolist(),
            colLabels=tbl_df.columns.tolist(),
            loc="center",
            bbox=[0.0, 0.25, 1.0, 0.48],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#0F172A")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "white")

        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Performance Bar Chart + ROC Curves
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
        metrics_plot = ["Test Accuracy", "Precision", "Recall", "F1-Score"]
        x = np.arange(len(summary_df))
        width = 0.19
        for idx, m_col in enumerate(metrics_plot):
            axes[0].bar(x + (idx - 1.5) * width, summary_df[m_col].astype(float), width=width, label=m_col)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(summary_df["Model"], rotation=25, ha="right", fontsize=8)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Held-Out Test Metrics Comparison")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
        for m_name, rc in roc_curves.items():
            axes[1].plot(rc["fpr"], rc["tpr"], label=f"{m_name} (AUC={rc['auc']:.3f})")
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].set_title("ROC Curves (Test Split)")
        axes[1].legend(fontsize=7.5, loc="lower right")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: Confusion Matrices
        n_cms = len(cms)
        if n_cms > 0:
            ncols = min(3, n_cms)
            nrows = int(np.ceil(n_cms / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(11, 4.2 * nrows))
            axes_flat = np.atleast_1d(axes).ravel()
            for ax_i in axes_flat[n_cms:]:
                ax_i.axis("off")

            for idx, (m_name, cm_list) in enumerate(cms.items()):
                cm_arr = np.array(cm_list)
                ax_c = axes_flat[idx]
                ax_c.imshow(cm_arr, cmap="Blues")
                ax_c.set_title(m_name, fontsize=9.5, fontweight="bold")
                ax_c.set_xticks(range(len(class_names)))
                ax_c.set_yticks(range(len(class_names)))
                ax_c.set_xticklabels(class_names, fontsize=8)
                ax_c.set_yticklabels(class_names, fontsize=8)
                ax_c.set_xlabel("Predicted")
                ax_c.set_ylabel("True")
                for i in range(cm_arr.shape[0]):
                    for j in range(cm_arr.shape[1]):
                        ax_c.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black", fontweight="bold")

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    buf.seek(0)
    return buf.getvalue()
