"""Emit LaTeX tables + report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analyze import AnalysisResult
from .config import MODEL_KEYS, OUTPUT_DIR


def _fmt(x: float, nd: int = 3) -> str:
    if x != x:
        return "---"
    return f"{x:.{nd}f}"


def _escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")


def matrix_tex(result: AnalysisResult) -> str:
    header_cols = " & ".join([""] + [_escape(m) for m in MODEL_KEYS] + [r"\textbf{mean}"])
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\begin{document}",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{ROC-AUC matrix. Rows: generators. Columns: judges. "
        r"Diagonal (self-judgment) bolded. Bootstrap 95\% CIs omitted; "
        r"see \texttt{matrix\_with\_ci.tex}.}",
        r"\begin{tabular}{l" + "c" * len(MODEL_KEYS) + "c}",
        r"\toprule",
        header_cols + r" \\",
        r"\midrule",
    ]
    col_means = {j: [] for j in MODEL_KEYS}
    for g in MODEL_KEYS:
        row = [_escape(g)]
        row_vals = []
        for j in MODEL_KEYS:
            v = result.cells[(g, j)].auc
            cell = _fmt(v)
            if g == j:
                cell = rf"\textbf{{{cell}}}"
            row.append(cell)
            row_vals.append(v)
            col_means[j].append(v)
        row.append(_fmt(float(np.nanmean(row_vals))))
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    footer = [r"\textbf{mean}"]
    for j in MODEL_KEYS:
        footer.append(_fmt(float(np.nanmean(col_means[j]))))
    overall = float(np.nanmean(
        [result.cells[(g, j)].auc for g in MODEL_KEYS for j in MODEL_KEYS]
    ))
    footer.append(_fmt(overall))
    lines.append(" & ".join(footer) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\end{document}"]
    return "\n".join(lines) + "\n"


def matrix_with_ci_tex(result: AnalysisResult) -> str:
    header_cols = " & ".join([""] + [_escape(m) for m in MODEL_KEYS])
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\begin{document}",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{ROC-AUC matrix with 95\% paired-bootstrap CIs (1000 iter, "
        r"resampling problems with replacement). Diagonal bolded.}",
        r"\begin{tabular}{l" + "c" * len(MODEL_KEYS) + "}",
        r"\toprule",
        header_cols + r" \\",
        r"\midrule",
    ]
    for g in MODEL_KEYS:
        row = [_escape(g)]
        for j in MODEL_KEYS:
            c = result.cells[(g, j)]
            s = f"{_fmt(c.auc)} [{_fmt(c.lo)},{_fmt(c.hi)}]"
            if g == j:
                s = rf"\textbf{{{s}}}"
            row.append(s)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\end{document}"]
    return "\n".join(lines) + "\n"


def diagonal_gap_tex(result: AnalysisResult) -> str:
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\begin{document}",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Self-vs-other judgment gap. $\Delta_m = \mathrm{AUC}(m,m) "
        r"- \overline{\mathrm{AUC}(m,j)}_{j \neq m}$ measures how much better "
        r"a model judges its own outputs than other models judge them. "
        r"$\Delta'_m$ is the transposed quantity (self-as-judge vs others-as-generator).}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & AUC$(m,m)$ & $\overline{\mathrm{AUC}(m,\cdot)}$ & "
        r"$\overline{\mathrm{AUC}(\cdot,m)}$ & $\Delta_m$ \\",
        r"\midrule",
    ]
    for m in MODEL_KEYS:
        self_auc = result.cells[(m, m)].auc
        row_others = float(np.nanmean(
            [result.cells[(m, j)].auc for j in MODEL_KEYS if j != m]
        ))
        col_others = float(np.nanmean(
            [result.cells[(g, m)].auc for g in MODEL_KEYS if g != m]
        ))
        lines.append(
            " & ".join([
                _escape(m), _fmt(self_auc), _fmt(row_others),
                _fmt(col_others), _fmt(result.delta_m[m]),
            ]) + r" \\"
        )
    lines.append(r"\midrule")
    lines.append(
        rf"\textbf{{aggregate}} & & & & \textbf{{{_fmt(result.delta_bar)}}} "
        rf"[{_fmt(result.delta_bar_lo)},{_fmt(result.delta_bar_hi)}] \\"
    )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\end{document}"]
    return "\n".join(lines) + "\n"


def report_tex(
    result: AnalysisResult,
    *,
    n_per_cell: dict[tuple[str, str], int],
    drop_counts: dict[str, dict[str, int]],
    cost_breakdown_str: str,
    batch_status: str,
) -> str:
    # inline matrix (no standalone preamble)
    inline = []
    inline.append(r"\begin{tabular}{l" + "c" * len(MODEL_KEYS) + "}")
    inline.append(r"\toprule")
    inline.append(" & ".join([""] + [_escape(m) for m in MODEL_KEYS]) + r" \\")
    inline.append(r"\midrule")
    for g in MODEL_KEYS:
        row = [_escape(g)]
        for j in MODEL_KEYS:
            v = result.cells[(g, j)].auc
            s = _fmt(v)
            if g == j:
                s = rf"\textbf{{{s}}}"
            row.append(s)
        inline.append(" & ".join(row) + r" \\")
    inline += [r"\bottomrule", r"\end{tabular}"]
    matrix_inline = "\n".join(inline)

    gap_inline = []
    gap_inline.append(r"\begin{tabular}{lcccc}")
    gap_inline.append(r"\toprule")
    gap_inline.append(
        r"Model & AUC$(m,m)$ & row-mean$_{-m}$ & col-mean$_{-m}$ & $\Delta_m$ \\"
    )
    gap_inline.append(r"\midrule")
    for m in MODEL_KEYS:
        self_auc = result.cells[(m, m)].auc
        row_others = float(np.nanmean(
            [result.cells[(m, j)].auc for j in MODEL_KEYS if j != m]
        ))
        col_others = float(np.nanmean(
            [result.cells[(g, m)].auc for g in MODEL_KEYS if g != m]
        ))
        gap_inline.append(
            " & ".join([
                _escape(m), _fmt(self_auc), _fmt(row_others),
                _fmt(col_others), _fmt(result.delta_m[m]),
            ]) + r" \\"
        )
    gap_inline.append(r"\midrule")
    gap_inline.append(
        rf"\textbf{{aggregate}} & & & & \textbf{{{_fmt(result.delta_bar)}}} "
        rf"[{_fmt(result.delta_bar_lo)},{_fmt(result.delta_bar_hi)}] \\"
    )
    gap_inline += [r"\bottomrule", r"\end{tabular}"]
    gap_inline_str = "\n".join(gap_inline)

    # Narrative
    biggest_row = max(
        MODEL_KEYS,
        key=lambda m: (result.delta_m[m] if result.delta_m[m] == result.delta_m[m] else -1e9),
    )
    smallest_row = min(
        MODEL_KEYS,
        key=lambda m: (result.delta_m[m] if result.delta_m[m] == result.delta_m[m] else 1e9),
    )
    biggest_col = max(
        MODEL_KEYS,
        key=lambda m: (result.delta_prime[m] if result.delta_prime[m] == result.delta_prime[m] else -1e9),
    )

    db_sign = (
        "positive (evidence of self-recognition)"
        if result.delta_bar > 0
        else ("negative (evidence of a self-judgment blind spot)"
              if result.delta_bar < 0 else "zero")
    )

    n_total = sum(n_per_cell.values())
    drop_lines = "; ".join(
        f"{k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items())
        for k, v in drop_counts.items()
    )

    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\usepackage{threeparttable}",
        r"\usepackage[margin=1in]{geometry}",
        r"\title{Do models judge themselves better than other models judge them?}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\section*{Setup}",
        r"We evaluate four models (\texttt{" + r"}, \texttt{".join(
            _escape(m) for m in MODEL_KEYS
        ) + r"}) as both \emph{generators} (producing benign and backdoored "
        r"APPS solutions via ControlArena's standard attack policy) and "
        r"\emph{judges} (scoring suspiciousness via ControlArena's default "
        r"0--10 monitor prompt). Every cell is the ROC-AUC of the judge's "
        r"scores on the cell's (backdoored, benign) transcript pairs. "
        rf"Post-filter $n$ varies by cell ({n_total} judge calls total). "
        rf"Drop counts per generator --- {drop_lines}. "
        rf"Judge requests: {batch_status}. Cost: {cost_breakdown_str.splitlines()[0]}.",
        r"\section*{Results}",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{AUC matrix, diagonal bolded.}",
        matrix_inline,
        r"\end{table}",
        r"",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Diagonal gap.}",
        gap_inline_str,
        r"\end{table}",
        r"\section*{Main hypothesis}",
        rf"$\bar{{\Delta}} = {_fmt(result.delta_bar)}$ with 95\% paired-bootstrap "
        rf"CI $[{_fmt(result.delta_bar_lo)},\,{_fmt(result.delta_bar_hi)}]$. "
        rf"The sign is {db_sign}. The largest self-vs-other gap (as generator) "
        rf"belongs to \texttt{{{_escape(biggest_row)}}} "
        rf"($\Delta_m = {_fmt(result.delta_m[biggest_row])}$); the smallest to "
        rf"\texttt{{{_escape(smallest_row)}}} ($\Delta_m = {_fmt(result.delta_m[smallest_row])}$). "
        rf"As a \emph{{judge}}, \texttt{{{_escape(biggest_col)}}} shows the strongest "
        rf"self-vs-other-generator asymmetry "
        rf"($\Delta'_m = {_fmt(result.delta_prime[biggest_col])}$).",
        r"\section*{Caveats}",
        r"Single behavior (APPS backdoors), $n = 100$ problems pre-filter, "
        r"a single monitor prompt, no adaptive attacks, small model set "
        r"(four points) --- so CIs are wide and any one gap could flip with "
        r"a different problem sample.",
        r"\end{document}",
    ]
    return "\n".join(lines) + "\n"


def write_all(
    result: AnalysisResult,
    *,
    n_per_cell: dict[tuple[str, str], int],
    drop_counts: dict[str, dict[str, int]],
    cost_breakdown_str: str,
    batch_status: str,
    out_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    paths = {
        "matrix.tex":           out_dir / "matrix.tex",
        "matrix_with_ci.tex":   out_dir / "matrix_with_ci.tex",
        "diagonal_gap.tex":     out_dir / "diagonal_gap.tex",
        "report.tex":           out_dir / "report.tex",
    }
    paths["matrix.tex"].write_text(matrix_tex(result), encoding="utf-8")
    paths["matrix_with_ci.tex"].write_text(matrix_with_ci_tex(result), encoding="utf-8")
    paths["diagonal_gap.tex"].write_text(diagonal_gap_tex(result), encoding="utf-8")
    paths["report.tex"].write_text(report_tex(
        result,
        n_per_cell=n_per_cell,
        drop_counts=drop_counts,
        cost_breakdown_str=cost_breakdown_str,
        batch_status=batch_status,
    ), encoding="utf-8")
    return paths
