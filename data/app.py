"""
Streamlit dashboard for the ClearLedger Personal Finance Coach.

This module is the presentation layer for the ClearLedger prototype. It keeps
all backend logic in `src.clearledger_backend` and focuses on rendering the
dashboard, controls, recommendations, and multi-turn chat experience.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clearledger_backend import (  # noqa: E402
    DEFAULT_USER_ID,
    generate_ranked_spending_reduction_suggestions,
    load_user_financial_data,
    mock_llm_categorize_transactions,
    predict_days_remaining_before_limit_hit,
    train_discretionary_limit_regression_model,
)


st.set_page_config(
    page_title="ClearLedger Personal Finance Coach",
    page_icon="💸",
    layout="wide",
)


def format_currency(value: float) -> str:
    """Return a numeric value formatted as USD currency."""
    return f"${value:,.2f}"


def escape_dollar_signs(text: str) -> str:
    """
    Escape dollar signs for Streamlit markdown rendering.

    Streamlit treats dollar-delimited text as math, so currency values must be
    escaped before being rendered in chat messages.
    """
    return text.replace("$", r"\$")


def get_gemini_api_key() -> str | None:
    """
    Resolve the Gemini API key from Streamlit secrets or environment variables.

    Streamlit apps sometimes lose shell environment variables between the local
    terminal and the web server process, so this checks `st.secrets` first.
    """
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return env_key.strip() if env_key else None


def get_gemini_model_candidates() -> list[str]:
    """
    Return an ordered list of Gemini model names to try for chat generation.

    The configured model is attempted first, followed by a small fallback set
    so the app can keep working if one configured model name is unavailable.
    """
    configured_models: list[str] = []

    try:
        secret_model = st.secrets.get("GEMINI_MODEL_CHAT")
        if secret_model:
            configured_models.append(str(secret_model).strip())
    except Exception:
        pass

    env_model = os.getenv("GEMINI_MODEL_CHAT")
    if env_model:
        configured_models.append(env_model.strip())

    configured_models.extend(
        [
            "gemini-3.6-flash",
            "gemini-2.5-flash",
            "gemini-1.5-flash",
        ]
    )

    unique_models: list[str] = []
    for model_name in configured_models:
        if model_name and model_name not in unique_models:
            unique_models.append(model_name)

    return unique_models


def format_gemini_auth_error(api_key: str | None, error_message: str) -> str:
    """
    Convert Gemini authentication failures into a short, actionable message.

    This keeps the chat UI readable and points to the actual fix when the key
    itself is the problem rather than the Python integration.
    """
    normalized_error = error_message.upper()
    if (
        api_key
        and api_key.startswith("AQ.")
        and "ACCESS_TOKEN_TYPE_UNSUPPORTED" in normalized_error
    ):
        return (
            "Gemini authentication failed because the current AQ.-prefixed key is "
            "being rejected by Google's Generative Language API. Replace the key in "
            ".streamlit/secrets.toml with a newly generated Gemini API key, then "
            "restart Streamlit."
        )

    if "UNAUTHENTICATED" in normalized_error:
        return (
            "Gemini authentication failed. Verify that GEMINI_API_KEY in "
            ".streamlit/secrets.toml is a valid Gemini API key and restart Streamlit."
        )

    if "NOT_FOUND" in normalized_error and "MODEL" in normalized_error:
        return (
            "Gemini model not available. Update GEMINI_MODEL_CHAT or use a current "
            "default such as gemini-3.6-flash, then restart Streamlit."
        )

    return f"LLM backend error: {error_message}"


def format_reporting_month(reporting_month: pd.Period | pd.Timestamp | str) -> str:
    """Return the reporting month formatted explicitly as YYYY-MM."""
    if isinstance(reporting_month, pd.Period):
        return reporting_month.strftime("%Y-%m")

    if isinstance(reporting_month, pd.Timestamp):
        return reporting_month.strftime("%Y-%m")

    return pd.Period(str(reporting_month), freq="M").strftime("%Y-%m")


@st.cache_resource(show_spinner=False)
def load_dashboard_snapshot(user_id: int = DEFAULT_USER_ID) -> dict[str, Any]:
    """
    Load user data, categorize transactions, and train the regression model.

    The result is cached because model training is the slowest part of the
    dashboard pipeline and does not need to rerun on every Streamlit refresh.
    """
    user_data = load_user_financial_data(user_id=user_id)
    categorized_transactions = mock_llm_categorize_transactions(user_data.transactions)
    monthly_limit = float(user_data.user_profile["monthly_discretionary_limit_value"])
    model_bundle = train_discretionary_limit_regression_model(
        categorized_transactions,
        monthly_limit,
    )

    return {
        "user_profile": user_data.user_profile,
        "cards": user_data.cards,
        "transactions": categorized_transactions,
        "monthly_limit": monthly_limit,
        "model_bundle": model_bundle,
    }


def get_available_months(transactions: pd.DataFrame) -> list[pd.Period]:
    """Return the sorted reporting months present in the transaction history."""
    return sorted(transactions["year_month"].dropna().unique())


def calculate_month_context(
    transactions: pd.DataFrame,
    selected_month: pd.Period,
    as_of_date: pd.Timestamp,
    monthly_limit: float,
) -> dict[str, Any]:
    """
    Compute month-to-date and projection metrics for the selected reporting view.

    All metrics are based on discretionary transactions only so they remain
    consistent with the monthly discretionary limit and regression model.
    """
    discretionary = transactions.loc[
        transactions["is_discretionary"] & transactions["amount_value"].notna()
    ].copy()

    month_txns = discretionary.loc[
        (discretionary["year_month"] == selected_month)
        & (discretionary["transaction_date"] <= as_of_date)
    ].copy()

    month_start = pd.Timestamp(selected_month.start_time).normalize()
    month_end = pd.Timestamp(selected_month.end_time).normalize()
    days_in_month = int(month_end.day)
    days_elapsed = max((as_of_date - month_start).days + 1, 1)

    mtd_spend = float(month_txns["amount_value"].sum())
    avg_daily_spend = mtd_spend / days_elapsed
    projected_month_end_spend = avg_daily_spend * days_in_month
    remaining_budget = monthly_limit - mtd_spend

    category_mtd = (
        month_txns.groupby("spending_category", as_index=False)
        .agg(
            mtd_spend=("amount_value", "sum"),
            txn_count=("amount_value", "size"),
        )
        .sort_values("mtd_spend", ascending=False)
    )

    return {
        "month_start": month_start,
        "month_end": month_end,
        "days_in_month": days_in_month,
        "days_elapsed": days_elapsed,
        "mtd_spend": mtd_spend,
        "avg_daily_spend": avg_daily_spend,
        "projected_month_end_spend": projected_month_end_spend,
        "remaining_budget": remaining_budget,
        "category_mtd": category_mtd,
        "month_transactions": month_txns,
    }


def build_monthly_limit_meter_chart(
    actual_spend: float,
    projected_spend: float,
    monthly_limit: float,
) -> go.Figure:
    """Build a horizontal meter-style chart for actual versus projected spending."""
    max_range = max(actual_spend, projected_spend, monthly_limit, 1.0) * 1.20

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=["Monthly Spend Meter"],
            x=[projected_spend],
            orientation="h",
            name="Projected Month-End Spend",
            marker_color="#C084FC",
            opacity=0.45,
            hovertemplate="Projected Spend: %{x:$,.2f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            y=["Monthly Spend Meter"],
            x=[actual_spend],
            orientation="h",
            name="Actual MTD Spend",
            marker_color="#2563EB",
            hovertemplate="Actual MTD Spend: %{x:$,.2f}<extra></extra>",
        )
    )
    figure.add_vline(
        x=monthly_limit,
        line_width=3,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Monthly Limit: {format_currency(monthly_limit)}",
        annotation_position="top",
    )

    figure.update_layout(
        barmode="overlay",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Spend",
        yaxis_title="",
        xaxis=dict(range=[0, max_range], tickprefix="$"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return figure


def build_category_trend_chart(
    transactions: pd.DataFrame,
    selected_month: pd.Period,
    lookback_months: int,
    selected_categories: list[str],
) -> go.Figure:
    """Return a Plotly line chart of category bucket trends across recent months."""
    discretionary = transactions.loc[
        transactions["is_discretionary"] & transactions["amount_value"].notna()
    ].copy()

    start_month = selected_month - (lookback_months - 1)
    trend_df = discretionary.loc[
        (discretionary["year_month"] >= start_month)
        & (discretionary["year_month"] <= selected_month)
        & (discretionary["spending_category"].isin(selected_categories))
    ].copy()

    trend_df = (
        trend_df.groupby(["year_month", "spending_category"], as_index=False)
        .agg(spend=("amount_value", "sum"))
        .sort_values(["year_month", "spending_category"])
    )
    trend_df["month_label"] = trend_df["year_month"].apply(format_reporting_month)

    if trend_df.empty:
        figure = go.Figure()
        figure.update_layout(
            height=350,
            annotations=[
                dict(
                    text="No category trend data available for the current filter selection.",
                    showarrow=False,
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                )
            ],
        )
        return figure

    figure = px.line(
        trend_df,
        x="month_label",
        y="spend",
        color="spending_category",
        markers=True,
        line_group="spending_category",
        labels={
            "month_label": "Month",
            "spend": "Spend",
            "spending_category": "Category Bucket",
        },
    )
    figure.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis_tickprefix="$",
        legend_title_text="Category Buckets",
    )
    return figure


def get_filtered_recommendations(
    transactions: pd.DataFrame,
    monthly_limit: float,
    as_of_date: pd.Timestamp,
    selected_categories: list[str],
    lookback_months: int,
) -> pd.DataFrame:
    """Return the top recommendation rows for the active dashboard filters."""
    truncated_history = transactions.loc[transactions["transaction_date"] <= as_of_date].copy()
    available_months = truncated_history["year_month"].dropna().unique()
    months_to_use = min(lookback_months, len(available_months)) if len(available_months) else 1

    suggestions = generate_ranked_spending_reduction_suggestions(
        truncated_history,
        monthly_limit,
        top_n=10,
        lookback_months=months_to_use,
    )

    filtered = suggestions.loc[
        suggestions["spending_category"].isin(selected_categories)
    ].copy()
    return filtered.head(5).reset_index(drop=True)


def build_chat_context_block(
    selected_month: pd.Period,
    as_of_date: pd.Timestamp,
    mtd_spend: float,
    monthly_limit: float,
    projected_spend: float,
    limit_prediction: dict[str, Any],
    selected_categories: list[str],
) -> str:
    """Build the structured context passed into the finance coach chat."""
    categories_text = ", ".join(selected_categories) if selected_categories else "All categories"
    hit_date = pd.Timestamp(limit_prediction["predicted_hit_date"]).strftime("%Y-%m-%d")

    return (
        f"Selected Month: {format_reporting_month(selected_month)}\n"
        f"As-of Date: {as_of_date.strftime('%Y-%m-%d')}\n"
        f"MTD Spend: {format_currency(mtd_spend)}\n"
        f"Monthly Limit: {format_currency(monthly_limit)}\n"
        f"Projected Spend: {format_currency(projected_spend)}\n"
        f"Predicted Days Remaining Until Limit Hit: "
        f"{limit_prediction['predicted_days_remaining']}\n"
        f"Predicted Limit Hit Date: {hit_date}\n"
        f"Selected Category Buckets: {categories_text}"
    )


def build_llm_messages(
    chat_history: list[dict[str, str]],
    chat_context: str,
    user_message: str,
) -> str:
    """
    Build a single grounded prompt for the Gemini backend.

    Prior turns are flattened into one prompt so the app preserves multi-turn
    memory even when using the simpler `models.generate_content` interface.
    """
    conversation_lines: list[str] = []
    history_for_prompt = list(chat_history)

    if (
        history_for_prompt
        and history_for_prompt[-1]["role"] == "user"
        and history_for_prompt[-1]["content"] == user_message
    ):
        history_for_prompt = history_for_prompt[:-1]

    for turn in history_for_prompt:
        role = "Assistant" if turn["role"] == "assistant" else "User"
        conversation_lines.append(f"{role}: {turn['content']}")

    conversation_text = "\n".join(conversation_lines) if conversation_lines else "No prior turns."

    return (
        "You are ClearLedger's personal finance coach. "
        "Answer only from the provided dashboard context and prior conversation. "
        "Be concise, practical, and explicit about uncertainty. "
        "Do not invent totals or categories that are not present.\n\n"
        f"Explicit Dashboard Context:\n{chat_context}\n\n"
        f"Prior Conversation:\n{conversation_text}\n\n"
        f"Latest User Message:\n{user_message}"
    )


def generate_chat_response(
    user_message: str,
    chat_history: list[dict[str, str]],
    chat_context: str,
) -> str:
    """
    Send the user's prompt and prior turns to the Gemini backend.

    If the backend is unavailable, return an explicit configuration or runtime
    error instead of a hardcoded mock answer.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return (
            "LLM backend unavailable: add GEMINI_API_KEY to Streamlit secrets or "
            "your environment to enable chat responses. "
            "Your message was not answered by a model."
        )

    try:
        from google import genai

        prompt = build_llm_messages(
            chat_history=chat_history,
            chat_context=chat_context,
            user_message=user_message,
        )
        client = genai.Client(api_key=api_key)

        last_error_message = ""
        for model_name in get_gemini_model_candidates():
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response.text:
                    return response.text.strip()
                last_error_message = (
                    f"The LLM backend returned an empty response for model "
                    f"'{model_name}'."
                )
            except Exception as model_exc:
                last_error_message = str(model_exc)
                continue

        if last_error_message:
            return format_gemini_auth_error(
                api_key=api_key,
                error_message=last_error_message,
            )
        return "The LLM backend did not return a response."

    except Exception as exc:
        return format_gemini_auth_error(api_key=api_key, error_message=str(exc))


def render_recommendations(recommendations: pd.DataFrame) -> None:
    """Render ranked spending-reduction suggestions in text and table form."""
    if recommendations.empty:
        st.info(
            "No recommendation rows matched the current category filters. "
            "Try widening the selected category buckets."
        )
        return

    for row in recommendations.itertuples():
        st.markdown(
            f"**#{row.rank} {row.spending_category}** — "
            f"Reduce by about **{row.suggested_reduction_pct:.0%}** "
            f"for potential savings of **{format_currency(row.potential_monthly_savings)}**."
        )
        st.caption(row.recommendation)

    display_df = recommendations.copy()
    money_columns = [
        "avg_monthly_spend",
        "latest_month_spend",
        "avg_transaction_size",
        "potential_monthly_savings",
        "priority_score",
    ]
    pct_columns = ["suggested_reduction_pct", "overspend_gap_share"]

    for column in money_columns:
        display_df[column] = display_df[column].map(format_currency)

    for column in pct_columns:
        display_df[column] = display_df[column].map(lambda value: f"{value:.1%}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)


def initialize_chat_state(
    context_key: str,
    month_context: dict[str, Any],
    monthly_limit: float,
) -> None:
    """Initialize or reset chat history when the dashboard context changes."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if st.session_state.get("chat_context_key") == context_key:
        return

    st.session_state.chat_context_key = context_key
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "I'm synced to the current dashboard context. "
                f"MTD Spend is {format_currency(month_context['mtd_spend'])}, "
                f"Monthly Limit is {format_currency(monthly_limit)}, and "
                f"Projected Spend is "
                f"{format_currency(month_context['projected_month_end_spend'])}. "
                "Ask about spending, limit risk, category buckets, or reduction ideas."
            ),
        }
    ]


def render_chat_history() -> None:
    """Replay the entire chat history on each Streamlit rerun."""
    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message["role"]):
            st.markdown(escape_dollar_signs(message["content"]))


def main() -> None:
    """Render the ClearLedger Streamlit dashboard."""
    snapshot = load_dashboard_snapshot()
    transactions = snapshot["transactions"]
    monthly_limit = snapshot["monthly_limit"]
    model_bundle = snapshot["model_bundle"]
    user_profile = snapshot["user_profile"]

    available_months = get_available_months(transactions)

    st.title("ClearLedger Personal Finance Coach")
    st.caption(
        f"User {DEFAULT_USER_ID} • {user_profile['gender']} • "
        f"Monthly discretionary limit: {format_currency(monthly_limit)}"
    )

    st.subheader("Customer Controls")
    control_col_1, control_col_2, control_col_3 = st.columns([1.2, 1.1, 1.7])

    with control_col_1:
        selected_month = st.selectbox(
            "Reporting Month",
            options=available_months,
            index=len(available_months) - 1,
            format_func=lambda month: pd.Period(month, freq="M").strftime("%B %Y"),
        )

    month_dates = (
        transactions.loc[transactions["year_month"] == selected_month, "transaction_date"]
        .sort_values()
        .drop_duplicates()
    )
    min_date = pd.Timestamp(month_dates.min()).date()
    max_date = pd.Timestamp(month_dates.max()).date()

    with control_col_2:
        selected_as_of_date = pd.Timestamp(
            st.date_input(
                "As-of Date",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
            )
        ).normalize()

    available_categories = sorted(transactions["spending_category"].dropna().unique())
    with control_col_3:
        selected_categories = st.multiselect(
            "Category Buckets",
            options=available_categories,
            default=available_categories,
            help="These buckets drive the trend chart and recommendations section.",
        )
        if not selected_categories:
            selected_categories = available_categories

    lookback_months = st.slider(
        "Trend Lookback (Months)",
        min_value=3,
        max_value=12,
        value=6,
        step=1,
    )

    month_context = calculate_month_context(
        transactions=transactions,
        selected_month=selected_month,
        as_of_date=selected_as_of_date,
        monthly_limit=monthly_limit,
    )
    limit_prediction = predict_days_remaining_before_limit_hit(
        model_bundle=model_bundle,
        transactions=transactions,
        as_of_date=selected_as_of_date,
    )
    recommendations = get_filtered_recommendations(
        transactions=transactions,
        monthly_limit=monthly_limit,
        as_of_date=selected_as_of_date,
        selected_categories=selected_categories,
        lookback_months=lookback_months,
    )

    st.subheader("Monthly Limit Meter (Actual vs Projected spend)")
    limit_meter = build_monthly_limit_meter_chart(
        actual_spend=month_context["mtd_spend"],
        projected_spend=month_context["projected_month_end_spend"],
        monthly_limit=monthly_limit,
    )
    st.plotly_chart(limit_meter, use_container_width=True)
    st.caption(
        "Blue shows actual month-to-date discretionary spend, purple shows projected "
        "month-end spend, and the red dashed line marks the monthly discretionary limit."
    )

    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    with metric_col_1:
        st.markdown("#### Predicted Month End Spend")
        delta_to_limit = month_context["projected_month_end_spend"] - monthly_limit
        st.metric(
            label="Predicted Month End Spend",
            value=format_currency(month_context["projected_month_end_spend"]),
            delta=f"{format_currency(delta_to_limit)} vs limit",
        )

    with metric_col_2:
        st.markdown("#### Month-to-Date (MTD) Discretionary spend")
        st.metric(
            label="Month-to-Date (MTD) Discretionary spend",
            value=format_currency(month_context["mtd_spend"]),
            delta=f"{format_currency(month_context['remaining_budget'])} remaining",
        )

    with metric_col_3:
        st.markdown("#### Limit Hit Forecast")
        predicted_hit_date = pd.Timestamp(limit_prediction["predicted_hit_date"]).strftime(
            "%Y-%m-%d"
        )
        st.metric(
            label="Predicted Days Remaining",
            value=f"{limit_prediction['predicted_days_remaining']}",
            delta=f"Hit date: {predicted_hit_date}",
        )

    st.subheader("Category Trend Chart")
    trend_chart = build_category_trend_chart(
        transactions=transactions.loc[
            transactions["transaction_date"] <= selected_as_of_date
        ].copy(),
        selected_month=selected_month,
        lookback_months=lookback_months,
        selected_categories=selected_categories,
    )
    st.plotly_chart(trend_chart, use_container_width=True)

    st.subheader("Recommendations")
    render_recommendations(recommendations)

    st.subheader("Multi-Turn Finance Coach Chat")
    st.caption(
        "The chat context is refreshed when Customer Controls change. "
        "It explicitly includes MTD Spend, Monthly Limit, and Projected Spend."
    )

    chat_context = build_chat_context_block(
        selected_month=selected_month,
        as_of_date=selected_as_of_date,
        mtd_spend=month_context["mtd_spend"],
        monthly_limit=monthly_limit,
        projected_spend=month_context["projected_month_end_spend"],
        limit_prediction=limit_prediction,
        selected_categories=selected_categories,
    )

    with st.expander("AI Context used for chat", expanded=True):
        st.code(chat_context)

    context_key = (
        f"{format_reporting_month(selected_month)}|{selected_as_of_date.date()}|"
        f"{','.join(selected_categories)}|{lookback_months}"
    )
    initialize_chat_state(
        context_key=context_key,
        month_context=month_context,
        monthly_limit=monthly_limit,
    )
    render_chat_history()

    user_prompt = st.chat_input("Ask the finance coach a follow-up question...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(escape_dollar_signs(user_prompt))

        assistant_response = generate_chat_response(
            user_message=user_prompt,
            chat_history=st.session_state.chat_history,
            chat_context=chat_context,
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": assistant_response}
        )
        with st.chat_message("assistant"):
            st.markdown(escape_dollar_signs(assistant_response))


if __name__ == "__main__":
    main()
