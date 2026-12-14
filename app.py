# ==============================================================================
# Project: Advanced Statistics & Probability — Part 2: Hypothesis Testing
# Method: Traditional Method (Hypotheses, Critical Value, Test Statistic, Decision)
# Supported Tests: Population Mean (Z & T), Population Proportion (Z), Variance (Chi-Square)
# ==============================================================================

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# --- Page Configuration & Header ---
st.set_page_config(page_title="Hypothesis Testing Calculator", page_icon="📊", layout="centered")
st.title("📊 Hypothesis Testing (Part 2)")
st.caption("Advanced Statistics & Probability — Traditional Method")


# ==============================================================================
# SECTION 1: Helper Function — Raw Data Parsing & Input Validation
# ==============================================================================
def parse_raw_data(text):
    """Converts comma/space-separated text into a clean NumPy array and prevents invalid inputs."""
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


# ==============================================================================
# SECTION 2: Helper Function — Distribution Curve & Rejection Region Plotting
# ==============================================================================
def plot_distribution(dist_name, df, tail, cv, stat):
    """Plots the sampling distribution, shades rejection regions, and marks C.V. and Test Statistic."""
    fig, ax = plt.subplots(figsize=(8, 4))

    if dist_name == "chi2":
        dist = stats.chi2(df)
        x_max = max(dist.ppf(0.999), stat * 1.15, (cv[1] if isinstance(cv, tuple) else cv) * 1.2)
        x = np.linspace(0, x_max, 600)
        # Render classic right-skewed Chi-Square shape starting from 0 (matches Lecture 7)
        y = stats.chi2(2).pdf(x * (2.0 / df))
    else:
        dist = stats.norm() if dist_name == "norm" else stats.t(df)
        limit = max(4.2, abs(stat) + 1.0, (abs(cv[1]) if isinstance(cv, tuple) else abs(cv)) + 1.0)
        x = np.linspace(-limit, limit, 600)
        y = dist.pdf(x)

    ax.plot(x, y, color="#0F766E", lw=2, label="Distribution Curve")

    # Shade Rejection Region(s) based on Alternative Hypothesis (H1)
    if tail == "≠ (Two-tailed)":
        c_low, c_high = cv
        ax.fill_between(x, y, where=(x <= c_low), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.fill_between(x, y, where=(x >= c_high), color="#EF4444", alpha=0.35)
        ax.axvline(c_low, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {c_low:.3f}, {c_high:.3f}")
        ax.axvline(c_high, color="#B91C1C", ls=":", lw=1.5)
    elif tail == "> (Right-tailed)":
        ax.fill_between(x, y, where=(x >= cv), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.axvline(cv, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {cv:.3f}")
    else:  # < (Left-tailed)
        ax.fill_between(x, y, where=(x <= cv), color="#EF4444", alpha=0.35, label="Rejection Region")
        ax.axvline(cv, color="#B91C1C", ls=":", lw=1.5, label=f"C.V. = {cv:.3f}")

    # Plot Calculated Test Statistic Line
    ax.axvline(stat, color="#1D4ED8", ls="--", lw=2.2, label=f"Test Value = {stat:.3f}")

    # Format Axes & Labels
    if dist_name == "chi2":
        ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_title(f"{dist_name.upper()} Distribution ({tail})")
    ax.set_xlabel("Test Statistic Value")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)


# ==============================================================================
# SECTION 3: Sidebar — Global Test Settings (Parameter, Tail Direction, Alpha)
# ==============================================================================
st.sidebar.header("⚙️ Test Settings")
test_choice = st.sidebar.selectbox(
    "1. Select Parameter",
    ["Population Mean (μ)", "Population Proportion (p)", "Population Variance (σ²)"]
)
tail = st.sidebar.selectbox(
    "2. Alternative Hypothesis (H₁)",
    ["≠ (Two-tailed)", "> (Right-tailed)", "< (Left-tailed)"]
)
alpha = st.sidebar.number_input(
    "3. Significance Level (α)",
    min_value=0.0001, max_value=0.9999, value=0.05, step=0.01, format="%.4f"
)

tail_sym = {"≠ (Two-tailed)": r"\neq", "> (Right-tailed)": ">", "< (Left-tailed)": "<"}[tail]
ready = False


# ==============================================================================
# SECTION 4: Test 1 — Population Mean (μ) [Auto-Selects Z-Test or T-Test]
# ==============================================================================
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
        # Rule: Use Z-test if σ is known OR sample size n >= 30; otherwise use T-test
        use_z = sigma_known or (n >= 30)
        std_used = sigma if sigma_known else s
        stat = (x_bar - mu0) / (std_used / np.sqrt(n))
        dist_name, df = ("norm", None) if use_z else ("t", n - 1)
        dist = stats.norm() if use_z else stats.t(df)
        label_stat = "Z" if use_z else "t"
        std_sym = r"\sigma" if sigma_known else "s"

        h0_tex, h1_tex = rf"H_0: \mu = {mu0}", rf"H_1: \mu {tail_sym} {mu0}"
        formula_tex = rf"{label_stat} = \frac{{\bar{{x}} - \mu_0}}{{{std_sym} / \sqrt{{n}}}} = \frac{{{x_bar:.3f} - {mu0}}}{{{std_used:.3f} / \sqrt{{{n}}}}} = {stat:.3f}"


# ==============================================================================
# SECTION 5: Test 2 — Population Proportion (p) [Z-Test]
# ==============================================================================
elif test_choice == "Population Proportion (p)":
    st.subheader("Test for Population Proportion (p)")
    p0 = st.number_input("Claimed Proportion (p₀)", min_value=0.0001, max_value=0.9999, value=0.70, format="%.4f")
    n = st.number_input("Sample Size (n)", min_value=1, value=45, step=1)
    prop_mode = st.radio("Sample Input", ["Number of Successes (x)", "Sample Proportion (p̂)"], horizontal=True)

    if prop_mode == "Number of Successes (x)":
        x_val = st.number_input("Number of Successes (x)", min_value=0, max_value=int(n), value=min(24, int(n)), step=1)
        p_hat = x_val / n
        st.info(f"Calculated → **p̂ = {x_val}/{n} = {p_hat:.4f}**")
    else:
        p_hat = st.number_input("Sample Proportion (p̂)", min_value=0.0, max_value=1.0, value=0.5333, format="%.4f")
    ready = True

    if ready and st.button("🚀 Run Hypothesis Test", type="primary"):
        stat = (p_hat - p0) / np.sqrt((p0 * (1 - p0)) / n)
        dist_name, df, dist, label_stat = "norm", None, stats.norm(), "Z"
        h0_tex, h1_tex = rf"H_0: p = {p0}", rf"H_1: p {tail_sym} {p0}"
        formula_tex = rf"Z = \frac{{\hat{{p}} - p_0}}{{\sqrt{{\frac{{p_0(1-p_0)}}{{n}}}}}} = \frac{{{p_hat:.3f} - {p0}}}{{\sqrt{{\frac{{{p0}(1-{p0})}}{{{n}}}}}}} = {stat:.3f}"


# ==============================================================================
# SECTION 6: Test 3 — Population Variance (σ²) [Chi-Square Test]
# ==============================================================================
else:
    st.subheader("Test for Population Variance (σ²)")
    var0 = st.number_input("Claimed Variance (σ₀²)", min_value=0.0001, value=225.0, format="%.4f")
    input_mode = st.radio("Data Input Mode", ["Summary Statistics", "Raw Data"], horizontal=True)

    if input_mode == "Summary Statistics":
        col1, col2 = st.columns(2)
        n = col1.number_input("Sample Size (n)", min_value=2, value=23, step=1)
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
        df = n - 1
        stat = (df * s2) / var0
        dist_name, dist, label_stat = "chi2", stats.chi2(df), r"\chi^2"
        h0_tex, h1_tex = rf"H_0: \sigma^2 = {var0}", rf"H_1: \sigma^2 {tail_sym} {var0}"
        formula_tex = rf"\chi^2 = \frac{{(n - 1)s^2}}{{\sigma_0^2}} = \frac{{{df} \times {s2:.3f}}}{{{var0}}} = {stat:.3f}"


# ==============================================================================
# SECTION 7: Unified Results Display (4-Step Traditional Method & Visualization)
# ==============================================================================
if "stat" in locals():
    st.divider()

    # Compute Critical Value(s) & Rejection Decision using Percent Point Function (PPF)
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

    # Step 4: Statistical Decision & Distribution Plot
    st.markdown("### Step 4: Decision & Conclusion")
    if reject:
        st.error(f"**Reject H₀** — The test value ({stat:.3f}) falls in the **Rejection Region**. The test is **statistically significant** at α = {alpha}.")
    else:
        st.success(f"**Fail to Reject H₀** — The test value ({stat:.3f}) falls in the **Acceptance Region**. The test is **not statistically significant** at α = {alpha}.")

    plot_distribution(dist_name, df, tail, cv, stat)
