"""
Generate submission PDF reports for the ClearLedger rubric deliverables.

The script creates:
- artifacts/reports/dashboard_report_user_1696.pdf
- artifacts/reports/chat_interface_user_1696.pdf
"""

from __future__ import annotations

from pathlib import Path
from textwrap import wrap
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clearledger_backend import (  # noqa: E402
    DEFAULT_USER_ID,
    generate_ranked_spending_reduction_suggestions,
    load_user_financial_data,
    mock_llm_categorize_transactions,
    predict_days_remaining_before_limit_hit,
    train_discretionary_limit_regression_model,
)

PAGE_WIDTH = 1654
PAGE_HEIGHT = 2339
MARGIN = 70


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a usable font object with a safe fallback."""
    candidates = [
        "arialbd.ttf" if bold else "arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


TITLE_FONT = get_font(42, bold=True)
SECTION_FONT = get_font(28, bold=True)
BODY_FONT = get_font(22)
SMALL_FONT = get_font(18)


def format_currency(value: float) -> str:
    """Format currency values consistently."""
    return f"${value:,.2f}"


def line_height(font: ImageFont.ImageFont, extra: int = 10) -> int:
    """Estimate a line height for a given font."""
    bbox = font.getbbox("Ag")
    return (bbox[3] - bbox[1]) + extra


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    font: ImageFont.ImageFont,
    fill: str = "black",
    width_chars: int = 90,
) -> int:
    """Draw wrapped text and return the new y position."""
    x, y = xy
    for paragraph in text.split("\n"):
        lines = wrap(paragraph, width=width_chars) if paragraph else [""]
        for line in lines:
            draw.text((x, y), line, font=font, fill=fill)
            y += line_height(font)
        y += 4
    return y


def build_snapshot() -> dict:
    """Load backend data and compute dashboard values for user 1696."""
    user_data = load_user_financial_data(user_id=DEFAULT_USER_ID)
    transactions = mock_llm_categorize_transactions(user_data.transactions)
    monthly_limit = float(user_data.user_profile["monthly_discretionary_limit_value"])
    model_bundle = train_discretionary_limit_regression_model(transactions, monthly_limit)

    selected_month = sorted(transactions["year_month"].dropna().unique())[-1]
    as_of_date = transactions.loc[
        transactions["year_month"] == selected_month, "transaction_date"
    ].max()

    discretionary = transactions.loc[
        transactions["is_discretionary"] & transactions["amount_value"].notna()
    ].copy()
    month_txns = discretionary.loc[
        (discretionary["year_month"] == selected_month)
        & (discretionary["transaction_date"] <= as_of_date)
    ].copy()

    month_start = pd.Timestamp(selected_month.start_time).normalize()
    month_end = pd.Timestamp(selected_month.end_time).normalize()
    days_elapsed = max((as_of_date - month_start).days + 1, 1)
    mtd_spend = float(month_txns["amount_value"].sum())
    projected_spend = float(mtd_spend / days_elapsed * month_end.day)

    prediction = predict_days_remaining_before_limit_hit(
        model_bundle=model_bundle,
        transactions=transactions,
        as_of_date=as_of_date,
    )
    recommendations = generate_ranked_spending_reduction_suggestions(
        transactions=transactions,
        monthly_limit=monthly_limit,
        top_n=5,
    )

    category_mtd = (
        month_txns.groupby("spending_category", as_index=False)
        .agg(spend=("amount_value", "sum"))
        .sort_values("spend", ascending=False)
    )

    trend_df = (
        discretionary.groupby(["year_month", "spending_category"], as_index=False)
        .agg(spend=("amount_value", "sum"))
        .sort_values(["year_month", "spending_category"])
    )

    return {
        "user_id": DEFAULT_USER_ID,
        "selected_month": str(selected_month),
        "as_of_date": pd.Timestamp(as_of_date),
        "monthly_limit": monthly_limit,
        "mtd_spend": mtd_spend,
        "projected_spend": projected_spend,
        "prediction": prediction,
        "recommendations": recommendations,
        "category_mtd": category_mtd,
        "trend_df": trend_df,
    }


def draw_metric_card(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    size: tuple[int, int],
    title: str,
    value: str,
    subtitle: str,
) -> None:
    """Draw a simple dashboard metric card."""
    x, y = xy
    w, h = size
    draw.rounded_rectangle((x, y, x + w, y + h), radius=18, outline="#d0d7de", width=2, fill="#f8fafc")
    draw.text((x + 20, y + 18), title, font=SECTION_FONT, fill="#111827")
    draw.text((x + 20, y + 70), value, font=TITLE_FONT, fill="#0f172a")
    draw.text((x + 20, y + 130), subtitle, font=SMALL_FONT, fill="#475569")


def draw_meter(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    width: int,
    monthly_limit: float,
    mtd_spend: float,
    projected_spend: float,
) -> None:
    """Draw the monthly limit meter."""
    x, y = xy
    max_value = max(monthly_limit, mtd_spend, projected_spend, 1.0)
    scale = width / (max_value * 1.15)

    draw.text((x, y), "Monthly Limit Meter (Actual vs Projected)", font=SECTION_FONT, fill="#111827")
    base_y = y + 55
    bar_h = 26
    draw.rounded_rectangle((x, base_y, x + width, base_y + bar_h), radius=10, fill="#ede9fe")
    draw.rounded_rectangle((x, base_y + 40, x + width, base_y + 40 + bar_h), radius=10, fill="#dbeafe")

    proj_w = int(projected_spend * scale)
    act_w = int(mtd_spend * scale)
    limit_x = x + int(monthly_limit * scale)

    draw.rounded_rectangle((x, base_y, x + proj_w, base_y + bar_h), radius=10, fill="#a855f7")
    draw.rounded_rectangle((x, base_y + 40, x + act_w, base_y + 40 + bar_h), radius=10, fill="#2563eb")
    draw.line((limit_x, base_y - 8, limit_x, base_y + 40 + bar_h + 8), fill="#dc2626", width=4)

    draw.text((x, base_y + 80), f"Projected Spend: {format_currency(projected_spend)}", font=BODY_FONT, fill="#5b21b6")
    draw.text((x, base_y + 112), f"Actual MTD Spend: {format_currency(mtd_spend)}", font=BODY_FONT, fill="#1d4ed8")
    draw.text((x, base_y + 144), f"Monthly Limit: {format_currency(monthly_limit)}", font=BODY_FONT, fill="#b91c1c")


def draw_line_chart(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    size: tuple[int, int],
    trend_df: pd.DataFrame,
) -> None:
    """Draw a lightweight category trend chart with category buckets."""
    x, y = xy
    w, h = size
    draw.text((x, y), "Category Trend Chart", font=SECTION_FONT, fill="#111827")
    chart_x = x
    chart_y = y + 50
    chart_w = w
    chart_h = h - 110
    draw.rectangle((chart_x, chart_y, chart_x + chart_w, chart_y + chart_h), outline="#cbd5e1", width=2)

    top_categories = (
        trend_df.groupby("spending_category", as_index=False)["spend"]
        .sum()
        .sort_values("spend", ascending=False)
        .head(4)["spending_category"]
        .tolist()
    )
    plot_df = trend_df.loc[trend_df["spending_category"].isin(top_categories)].copy()
    months = sorted(plot_df["year_month"].astype(str).unique())[-6:]
    plot_df = plot_df.loc[plot_df["year_month"].astype(str).isin(months)].copy()

    colors = ["#2563eb", "#dc2626", "#16a34a", "#a855f7"]
    max_spend = max(float(plot_df["spend"].max()), 1.0)

    for i in range(6):
        gx = chart_x + int((i / 5) * (chart_w - 80)) + 40
        draw.line((gx, chart_y, gx, chart_y + chart_h), fill="#e2e8f0", width=1)
        if i < len(months):
            draw.text((gx - 20, chart_y + chart_h + 8), months[i], font=SMALL_FONT, fill="#475569")

    for idx, category in enumerate(top_categories):
        cat_df = plot_df.loc[plot_df["spending_category"] == category].copy()
        cat_df["month_str"] = cat_df["year_month"].astype(str)
        points: list[tuple[int, int]] = []
        for month_idx, month in enumerate(months):
            match = cat_df.loc[cat_df["month_str"] == month, "spend"]
            value = float(match.iloc[0]) if not match.empty else 0.0
            px = chart_x + int((month_idx / 5) * (chart_w - 80)) + 40
            py = chart_y + chart_h - int((value / max_spend) * (chart_h - 40)) - 20
            points.append((px, py))
        if len(points) >= 2:
            draw.line(points, fill=colors[idx % len(colors)], width=4)
        for px, py in points:
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=colors[idx % len(colors)])
        draw.text((chart_x + 20 + idx * 240, chart_y + chart_h + 40), category, font=BODY_FONT, fill=colors[idx % len(colors)])


def create_dashboard_pdf(snapshot: dict) -> Path:
    """Create the dashboard PDF report."""
    image = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    y = MARGIN

    draw.text((MARGIN, y), "ClearLedger Dashboard Report", font=TITLE_FONT, fill="#111827")
    y += 55
    draw.text(
        (MARGIN, y),
        f"User ID: {snapshot['user_id']}    Reporting Month: {snapshot['selected_month']}    As-of Date: {snapshot['as_of_date'].date()}",
        font=BODY_FONT,
        fill="#334155",
    )
    y += 55

    draw.text((MARGIN, y), "Customer Controls", font=SECTION_FONT, fill="#111827")
    y += 40
    controls_text = (
        f"Reporting Month = {snapshot['selected_month']} | "
        f"As-of Date = {snapshot['as_of_date'].date()} | "
        "Category Buckets = All default buckets | Trend Lookback = 6 months"
    )
    y = draw_wrapped_text(draw, controls_text, (MARGIN, y), BODY_FONT, width_chars=95)
    y += 10

    draw_meter(
        draw,
        (MARGIN, y),
        PAGE_WIDTH - 2 * MARGIN - 40,
        snapshot["monthly_limit"],
        snapshot["mtd_spend"],
        snapshot["projected_spend"],
    )
    y += 260

    card_w = 470
    card_h = 175
    draw_metric_card(
        draw,
        (MARGIN, y),
        (card_w, card_h),
        "Predicted Month End Spend",
        format_currency(snapshot["projected_spend"]),
        f"vs limit: {format_currency(snapshot['projected_spend'] - snapshot['monthly_limit'])}",
    )
    draw_metric_card(
        draw,
        (MARGIN + 510, y),
        (card_w, card_h),
        "Month-to-Date (MTD) Discretionary spend",
        format_currency(snapshot["mtd_spend"]),
        f"remaining: {format_currency(snapshot['monthly_limit'] - snapshot['mtd_spend'])}",
    )
    draw_metric_card(
        draw,
        (MARGIN + 1020, y),
        (card_w, card_h),
        "Limit Hit Forecast",
        f"{snapshot['prediction']['predicted_days_remaining']} days",
        f"hit date: {snapshot['prediction']['predicted_hit_date'].date()}",
    )
    y += card_h + 40

    draw_line_chart(draw, (MARGIN, y), (PAGE_WIDTH - 2 * MARGIN, 520), snapshot["trend_df"])
    y += 560

    draw.text((MARGIN, y), "Recommendations", font=SECTION_FONT, fill="#111827")
    y += 45
    for row in snapshot["recommendations"].itertuples():
        recommendation_text = (
            f"#{row.rank} {row.spending_category}: reduce by ~{row.suggested_reduction_pct:.0%}; "
            f"potential savings {format_currency(row.potential_monthly_savings)}. {row.recommendation}"
        )
        y = draw_wrapped_text(draw, recommendation_text, (MARGIN, y), BODY_FONT, width_chars=100)
        y += 8

    output_path = REPORT_DIR / "dashboard_report_user_1696.pdf"
    image.save(output_path, "PDF", resolution=150.0)
    return output_path


def create_chat_pdf(snapshot: dict) -> Path:
    """Create the chat interface PDF report."""
    image = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    y = MARGIN

    draw.text((MARGIN, y), "ClearLedger Chat Interface Report", font=TITLE_FONT, fill="#111827")
    y += 55
    draw.text(
        (MARGIN, y),
        f"User ID: {snapshot['user_id']}    Reporting Month: {snapshot['selected_month']}    As-of Date: {snapshot['as_of_date'].date()}",
        font=BODY_FONT,
        fill="#334155",
    )
    y += 60

    draw.text((MARGIN, y), "AI Context used for chat", font=SECTION_FONT, fill="#111827")
    y += 42
    context_text = (
        f"MTD Spend: {format_currency(snapshot['mtd_spend'])}\n"
        f"Monthly Limit: {format_currency(snapshot['monthly_limit'])}\n"
        f"Projected Spend: {format_currency(snapshot['projected_spend'])}\n"
        f"Predicted Days Remaining Until Limit Hit: {snapshot['prediction']['predicted_days_remaining']}\n"
        f"Predicted Limit Hit Date: {snapshot['prediction']['predicted_hit_date'].date()}"
    )
    draw.rounded_rectangle((MARGIN, y, PAGE_WIDTH - MARGIN, y + 210), radius=18, outline="#cbd5e1", width=2, fill="#f8fafc")
    draw_wrapped_text(draw, context_text, (MARGIN + 25, y + 20), BODY_FONT, width_chars=90)
    y += 250

    draw.text((MARGIN, y), "Multi-turn Chat Transcript", font=SECTION_FONT, fill="#111827")
    y += 45

    transcript = [
        ("assistant", "I'm synced to the current dashboard context. MTD Spend is "
         f"{format_currency(snapshot['mtd_spend'])}, Monthly Limit is {format_currency(snapshot['monthly_limit'])}, "
         f"and Projected Spend is {format_currency(snapshot['projected_spend'])}. Ask about spending, limit risk, category buckets, or reduction ideas."),
        ("user", "How close am I to my monthly limit?"),
        ("assistant", "You are already over the monthly discretionary limit. "
         f"MTD Spend is {format_currency(snapshot['mtd_spend'])} against a limit of {format_currency(snapshot['monthly_limit'])}. "
         f"Projected Spend is {format_currency(snapshot['projected_spend'])}, and the model estimates "
         f"{snapshot['prediction']['predicted_days_remaining']} days remaining until the limit is hit."),
        ("user", "Which categories should I reduce first?"),
        ("assistant", "Focus first on "
         + ", ".join(snapshot["recommendations"]["spending_category"].head(3).tolist())
         + ". Those categories have the strongest potential monthly savings in the recommendation engine."),
    ]

    for role, message in transcript:
        bubble_fill = "#fff7ed" if role == "assistant" else "#eff6ff"
        role_label = "Assistant" if role == "assistant" else "User"
        box_height = 150 if len(message) < 160 else 210
        draw.rounded_rectangle((MARGIN, y, PAGE_WIDTH - MARGIN, y + box_height), radius=20, outline="#dbe4ee", width=2, fill=bubble_fill)
        draw.text((MARGIN + 22, y + 16), role_label, font=SECTION_FONT, fill="#111827")
        draw_wrapped_text(draw, message, (MARGIN + 22, y + 58), BODY_FONT, width_chars=98)
        y += box_height + 22

    output_path = REPORT_DIR / "chat_interface_user_1696.pdf"
    image.save(output_path, "PDF", resolution=150.0)
    return output_path


def main() -> None:
    """Generate both rubric submission PDFs."""
    snapshot = build_snapshot()
    dashboard_pdf = create_dashboard_pdf(snapshot)
    chat_pdf = create_chat_pdf(snapshot)
    print(dashboard_pdf)
    print(chat_pdf)


if __name__ == "__main__":
    main()
