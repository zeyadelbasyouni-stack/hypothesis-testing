import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Hypothesis Testing Calculator", page_icon="📊", layout="centered")
st.title("📊 Hypothesis Testing (Part 2)")
st.caption("Advanced Statistics & Probability — Traditional Method")

# Convert raw text numbers into a clean array and validate them
def parse_raw_data(text):
    try:
        values = [float(x.strip()) for x in text.replace("\n", ",").replace(" ", ",").split(",") if x.strip()]
    except ValueError:
        st.error("❌ Invalid input: Please enter numbers only separated by commas or spaces.")
        return None
    if len(values) < 2:
        st.error("❌ Raw data must contain at least 2 numbers.")
        return None
    arr = np.array(values)
    if np.std(arr, ddof=1) == 0:
        st.error("❌ Standard deviation is 0 (all values are identical). Cannot compute test statistic.")
        return None
    return arr

# Plot the distribution curve, shade rejection region(s), and mark C.V., percentages & Test Value
def plot_distribution(dist_name, df, tail, cv, stat, alpha):
    fig, ax = plt.subplots(figsize=(8, 4))

    if dist_name == "chi2":
        # Chi-Square starts at 0 and is right-skewed
        dist = stats.chi2(df)
        high_cv = cv[1] if tail == "≠ (Two-tailed)" else cv
        x_max = max(dist.ppf(0.999), stat * 1.15, high_cv * 1.3)
        x = np.linspace(0, x_max, 600)
    else:
        # Normal (Z) and Student's t are symmetric around 0
        dist = stats.norm() if dist_name == "norm" else stats.t(df)
        high_cv = abs(cv[1]) if tail == "≠ (Two-tailed)" else abs(cv)
        limit = max(4.2, abs(stat) + 1.2, high_cv + 1.5)
        x = np.linspace(-limit, limit, 600)

    y = dist.pdf(x)
    y_max = float(np.max(y))
    ax.plot(x, y, color="#0F766E", lw=2, label="Distribution Curve")

    # Format percentages for Acceptance and Rejection regions
    acc_pct = f"{(1 - alpha) * 100:.4g}%"
    tail_pct = f"{(alpha / 2) * 100:.4g}%" if tail == "≠ (Two-tailed)" else f"{alpha * 100:.4g}%"
    x_span = x[-1] - x[0]

    # Shade rejection region(s) & write C.V. numbers and percentages on the graph
    if tail == "≠ (Two-tailed)":
        c_low, c_high = cv
        ax.fill_between(x, y, where=(x <= c_low), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.fill_between(x, y, where=(x >= c_high), color="#EF4444", alpha=0.35)
        ax.axvline(c_low, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {c_low:.3f}, {c_high:.3f}")
        ax.axvline(c_high, color="#B91C1C", ls=":", lw=1.5)

        # Write C.V. numbers next to the left & right vertical lines
        right_cv_str = f"{c_high:.3f}" if dist_name == "chi2" else f"+{c_high:.3f}"
        ax.text(c_low - 0.015 * x_span, y_max * 0.86, f"{c_low:.3f}", color="#B91C1C", fontsize=9.5, fontweight="bold", ha="right")
        ax.text(c_high + 0.015 * x_span, y_max * 0.86, right_cv_str, color="#B91C1C", fontsize=9.5, fontweight="bold", ha="left")

        # Write tail percentages on left & right rejection regions
        left_pt = c_low * 0.55 if dist_name == "chi2" else c_low - 0.03 * x_span
        left_txt = max(0.02 * x_span, c_low * 0.35) if dist_name == "chi2" else c_low - 0.09 * x_span
        left_ha = "center" if dist_name == "chi2" else "right"
        ax.annotate(tail_pct, xy=(left_pt, y_max * 0.04), xytext=(left_txt, y_max * 0.18),
                    ha=left_ha, fontsize=10, fontweight="bold", color="#374151",
                    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1))

        ax.annotate(tail_pct, xy=(c_high + 0.03 * x_span, y_max * 0.04), xytext=(c_high + 0.09 * x_span, y_max * 0.18),
                    ha="left", fontsize=10, fontweight="bold", color="#374151",
                    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1))

        # Write acceptance percentage in the center
        x_mid = float(np.clip(dist.median(), c_low + 0.1 * (c_high - c_low), c_high - 0.1 * (c_high - c_low))) if dist_name == "chi2" else 0.0
        ax.text(x_mid, y_max * 0.18, acc_pct, ha="center", va="center", fontsize=12, fontweight="bold", color="#1F2937")

    elif tail == "> (Right-tailed)":
        ax.fill_between(x, y, where=(x >= cv), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.axvline(cv, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {cv:.3f}")

        # Write C.V. number on the right line & percentages
        cv_str = f"+{cv:.3f}" if (dist_name != "chi2" and cv > 0) else f"{cv:.3f}"
        ax.text(cv + 0.015 * x_span, y_max * 0.86, cv_str, color="#B91C1C", fontsize=9.5, fontweight="bold", ha="left")
        ax.annotate(tail_pct, xy=(cv + 0.03 * x_span, y_max * 0.04), xytext=(cv + 0.09 * x_span, y_max * 0.18),
                    ha="left", fontsize=10, fontweight="bold", color="#374151",
                    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1))

        x_mid = min(float(dist.median()), cv * 0.55) if dist_name == "chi2" else min(0.0, cv - 0.15 * x_span)
        ax.text(x_mid, y_max * 0.18, acc_pct, ha="center", va="center", fontsize=12, fontweight="bold", color="#1F2937")

    else:
        ax.fill_between(x, y, where=(x <= cv), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.axvline(cv, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {cv:.3f}")

        # Write C.V. number on the left line & percentages
        ax.text(cv - 0.015 * x_span, y_max * 0.86, f"{cv:.3f}", color="#B91C1C", fontsize=9.5, fontweight="bold", ha="right")
        left_pt = cv * 0.55 if dist_name == "chi2" else cv - 0.03 * x_span
        left_txt = max(0.02 * x_span, cv * 0.35) if dist_name == "chi2" else cv - 0.09 * x_span
        left_ha = "center" if dist_name == "chi2" else "right"
        ax.annotate(tail_pct, xy=(left_pt, y_max * 0.04), xytext=(left_txt, y_max * 0.18),
                    ha=left_ha, fontsize=10, fontweight="bold", color="#374151",
                    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1))

        x_mid = max(float(dist.median()), cv * 1.35) if dist_name == "chi2" else max(0.0, cv + 0.15 * x_span)
        ax.text(x_mid, y_max * 0.18, acc_pct, ha="center", va="center", fontsize=12, fontweight="bold", color="#1F2937")

    # Mark calculated test statistic
    ax.axvline(stat, color="#1D4ED8", ls="--", lw=2.2, label=f"Test Value = {stat:.3f}")

    if dist_name == "chi2":
        ax.set_xlim(left=0)
    ax.set_ylim(0, y_max * 1.15)
    ax.set_title(f"{dist_name.upper()} Distribution ({tail})")
    ax.set_xlabel("Test Statistic Value")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

# Sidebar settings
st.sidebar.header("⚙️ Test Settings")
test_choice = st.sidebar.selectbox("1. Select Parameter", ["Population Mean (μ)", "Population Proportion (p)", "Population Variance (σ²)"])
tail = st.sidebar.selectbox("2. Alternative Hypothesis (H₁)", ["≠ (Two-tailed)", "> (Right-tailed)", "< (Left-tailed)"])
alpha = st.sidebar.number_input("3. Significance Level (α)", min_value=0.0001, max_value=0.9999, value=0.05, step=0.01, format="%.4f")

tail_sym = {"≠ (Two-tailed)": r"\neq", "> (Right-tailed)": ">", "< (Left-tailed)": "<"}[tail]
ready = False
stat = None

# 1. Hypothesis Test for Population Mean (μ)
if test_choice == "Population Mean (μ)":
    st.subheader("Test for Population Mean (μ)")
    mu0 = st.number_input("Claimed Mean (μ₀)", value=8.0, format="%.4f")
    sigma_known = st.checkbox("Population Standard Deviation (σ) is known?", value=True)
    if sigma_known:
        sigma = st.number_input("Population Std Dev (σ)", min_value=0.0001, value=0.6, format="%.4f")

    input_mode = st.radio("Data Input Mode", ["Summary Statistics", "Raw Data"], horizontal=True)
    if input_mode == "Summary Statistics":
        col1, col2 = st.columns(2)
        n = col1.number_input("Sample Size (n)", min_value=2, value=32, step=1)
        x_bar = col2.number_input("Sample Mean (x̄)", value=8.2, format="%.4f")
        s = None if sigma_known else st.number_input("Sample Std Dev (s)", min_value=0.0001, value=1.8, format="%.4f")
        ready = True
    else:
        raw_text = st.text_area("Enter sample values (comma or space separated)", "55, 60, 55, 70, 55, 60, 56, 60")
        arr = parse_raw_data(raw_text)
        if arr is not None:
            n, x_bar, s = len(arr), float(np.mean(arr)), float(np.std(arr, ddof=1))
            st.info(f"Calculated from Raw Data → **n = {n}**, **x̄ = {x_bar:.3f}**, **s = {s:.3f}**")
            ready = True

    if ready and st.button("🚀 Run Hypothesis Test", type="primary"):
        # Rule: Use Z-test if σ is known or n >= 30; otherwise use T-test (df = n - 1)
        use_z = sigma_known or (n >= 30)
        std_used = sigma if sigma_known else s
        stat = (x_bar - mu0) / (std_used / np.sqrt(n))   # Formula: (x̄ - μ₀) / (std / √n)
        dist_name, df = ("norm", None) if use_z else ("t", n - 1)
        dist = stats.norm() if use_z else stats.t(df)
        label_stat = "Z" if use_z else "t"
        std_sym = r"\sigma" if sigma_known else "s"

        h0_tex, h1_tex = rf"H_0: \mu = {mu0}", rf"H_1: \mu {tail_sym} {mu0}"
        formula_tex = rf"{label_stat} = \frac{{\bar{{x}} - \mu_0}}{{{std_sym} / \sqrt{{n}}}} = \frac{{{x_bar:.3f} - {mu0}}}{{{std_used:.3f} / \sqrt{{{n}}}}} = {stat:.3f}"

# 2. Hypothesis Test for Population Proportion (p)
elif test_choice == "Population Proportion (p)":
    st.subheader("Test for Population Proportion (p)")
    p0 = st.number_input("Claimed Proportion (p₀)", min_value=0.0001, max_value=0.9999, value=0.70, format="%.4f")
    n = st.number_input("Sample Size (n)", min_value=1, value=45, step=1)
    prop_mode = st.radio("Sample Input", ["Number of Successes (x)", "Sample Proportion (p̂)"], horizontal=True)

    if prop_mode == "Number of Successes (x)":
        x_val = st.number_input("Number of Successes (x)", min_value=0, max_value=int(n), value=min(24, int(n)), step=1)
        p_hat = x_val / n   # Sample proportion: p̂ = x / n
        st.info(f"Calculated → **p̂ = {x_val}/{n} = {p_hat:.4f}**")
    else:
        p_hat = st.number_input("Sample Proportion (p̂)", min_value=0.0, max_value=1.0, value=0.5333, format="%.4f")
    ready = True

    if ready and st.button("🚀 Run Hypothesis Test", type="primary"):
        # Formula: Z = (p̂ - p₀) / √(p₀(1 - p₀) / n)
        stat = (p_hat - p0) / np.sqrt((p0 * (1 - p0)) / n)
        dist_name, df, dist = "norm", None, stats.norm()
        h0_tex, h1_tex = rf"H_0: p = {p0}", rf"H_1: p {tail_sym} {p0}"
        formula_tex = rf"Z = \frac{{\hat{{p}} - p_0}}{{\sqrt{{\frac{{p_0(1-p_0)}}{{n}}}}}} = \frac{{{p_hat:.3f} - {p0}}}{{\sqrt{{\frac{{{p0}(1-{p0})}}{{{n}}}}}}} = {stat:.3f}"

# 3. Hypothesis Test for Population Variance (σ²)
else:
    st.subheader("Test for Population Variance (σ²)")
    var0 = st.number_input("Claimed Variance (σ₀²)", min_value=0.0001, value=225.0, format="%.4f")
    input_mode = st.radio("Data Input Mode", ["Summary Statistics", "Raw Data"], horizontal=True)

    if input_mode == "Summary Statistics":
        col1, col2 = st.columns(2)
        n = col1.number_input("Sample Size (n)", min_value=2, value=7, step=1)
        var_type = col2.radio("Given Value", ["Sample Variance (s²)", "Sample Std Dev (s)"])
        val = st.number_input(f"Enter {var_type}", min_value=0.0001, value=198.0, format="%.4f")
        s2 = val if "Variance" in var_type else val ** 2
        ready = True
    else:
        raw_text = st.text_area("Enter sample values (comma or space separated)", "25, 30, 5, 15, 18, 42, 16, 9, 10, 12, 12, 38, 8, 14, 27")
        arr = parse_raw_data(raw_text)
        if arr is not None:
            n, s2 = len(arr), float(np.var(arr, ddof=1))
            st.info(f"Calculated from Raw Data → **n = {n}**, **s² = {s2:.3f}**")
            ready = True

    if ready and st.button("🚀 Run Hypothesis Test", type="primary"):
        # Formula: χ² = (n - 1)s² / σ₀²
        df = n - 1
        stat = (df * s2) / var0
        dist_name, dist = "chi2", stats.chi2(df)
        h0_tex, h1_tex = rf"H_0: \sigma^2 = {var0}", rf"H_1: \sigma^2 {tail_sym} {var0}"
        formula_tex = rf"\chi^2 = \frac{{(n - 1)s^2}}{{\sigma_0^2}} = \frac{{{df} \times {s2:.3f}}}{{{var0}}} = {stat:.3f}"

# Display 4-Step Traditional Method Results & Graph
if stat is not None:
    st.divider()

    # Step 2 calculation: Critical Value(s) using Inverse CDF (ppf)
    if tail == "≠ (Two-tailed)":
        cv = (dist.ppf(alpha / 2), dist.ppf(1 - alpha / 2))
        reject = (stat <= cv[0]) or (stat >= cv[1])
        cv_text = f"{cv[0]:.3f}  and  {cv[1]:.3f}"
    elif tail == "> (Right-tailed)":
        cv = dist.ppf(1 - alpha)
        reject = stat >= cv
        cv_text = f"{cv:.3f}"
    else:
        cv = dist.ppf(alpha)
        reject = stat <= cv
        cv_text = f"{cv:.3f}"

    # Step 1: Hypotheses
    st.markdown("### Step 1: Statistical Hypotheses")
    st.latex(h0_tex + r"\quad , \quad " + h1_tex)

    # Step 2: Critical Value(s)
    st.markdown("### Step 2: Critical Value(s)")
    df_info = f" (df = {df})" if df is not None else ""
    st.write(f"**Test Used:** {dist_name.upper()}-Test{df_info} | **α = {alpha}**")
    st.write(f"**Critical Value(s):** `{cv_text}`")

    # Step 3: Test Statistic
    st.markdown("### Step 3: Test Statistic")
    st.latex(formula_tex)

    # Step 4: Decision & Plot
    st.markdown("### Step 4: Decision & Conclusion")
    if reject:
        st.error(f"**Reject H₀** — The test value ({stat:.3f}) falls in the **Rejection Region**. The test is **statistically significant** at α = {alpha}.")
    else:
        st.success(f"**Fail to Reject H₀** — The test value ({stat:.3f}) falls in the **Acceptance Region**. The test is **not statistically significant** at α = {alpha}.")

    plot_distribution(dist_name, df, tail, cv, stat, alpha)
