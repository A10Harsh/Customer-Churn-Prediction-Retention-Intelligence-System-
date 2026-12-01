"""Business-facing Streamlit pages; writes occur only on form submission."""

import pandas as pd
import streamlit as st

from app import charts
from app.client import DashboardAPIError
from app.data import (
    CATEGORIES,
    NUMERIC,
    PREDICTORS,
    cached_read,
    claim_submission,
    invalidate_reads,
    parse_batch_csv,
    prediction_view,
    probability,
    release_submission,
    remember_selection,
    synthetic_template,
    validate_customer,
)


def _call(action, *, missing_ok=False):
    try:
        return action()
    except DashboardAPIError as exc:
        if not (missing_ok and exc.status_code == 404):
            st.error(str(exc))
    except ValueError as exc:
        st.error(str(exc))
    return None


def _plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def _customer_fields(prefix: str, defaults: dict | None = None) -> dict:
    defaults = defaults or {}
    payload = {}
    left, right = st.columns(2)
    for index, (name, options) in enumerate(CATEGORIES.items()):
        target = left if index % 2 == 0 else right
        default = defaults.get(name, "Yes" if name == "PhoneService" else options[0])
        payload[name] = target.selectbox(
            name.replace("Citizen", " citizen"),
            options,
            index=options.index(default) if default in options else 0,
            key=f"{prefix}:{name}",
        )
    for index, name in enumerate(NUMERIC):
        target = left if index % 2 == 0 else right
        default = defaults.get(name, 0 if name in {"SeniorCitizen", "tenure"} else 0.0)
        default = (
            int(default) if name in {"SeniorCitizen", "tenure"} else float(default)
        )
        payload[name] = target.number_input(
            name.replace("Charges", " charges"),
            min_value=0 if name in {"SeniorCitizen", "tenure"} else 0.0,
            max_value=1 if name == "SeniorCitizen" else None,
            value=default,
            step=1 if name in {"SeniorCitizen", "tenure"} else 0.01,
            key=f"{prefix}:{name}",
        )
    return payload


def executive_overview(client):
    st.title("Executive overview")
    st.caption(
        "Current portfolio risk uses only the latest saved prediction "
        "for each customer."
    )
    page = st.session_state.get("priority_page", 0)
    report = _call(
        lambda: cached_read(
            st.session_state,
            f"portfolio:{page}",
            lambda: client.portfolio(limit=20, offset=page * 20),
        )
    )
    if report is None:
        return
    if report["total_customers"] == 0:
        st.info("No customers have been saved yet. Create a customer to begin.")
        return
    coverage = report["scored_customers"] / report["total_customers"]
    top = st.columns(3)
    top[0].metric("Customers", f"{report['total_customers']:,}")
    top[1].metric("Unique customers scored", f"{report['scored_customers']:,}")
    top[2].metric("Prediction coverage", probability(coverage))
    second = st.columns(3)
    second[0].metric("High-risk customers", f"{report['high_risk_customers']:,}")
    second[1].metric(
        "Predicted high-risk share",
        "—"
        if report["high_risk_percentage"] is None
        else f"{report['high_risk_percentage']:.1f}%",
    )
    second[2].metric(
        "Average calibrated probability", probability(report["average_probability"])
    )
    st.metric(
        "High-risk monthly charges exposure",
        "—"
        if report["high_risk_monthly_charges_exposure"] is None
        else f"{report['high_risk_monthly_charges_exposure']:,.2f}",
    )
    st.caption(
        "Monthly charges exposure is the sum of current monthly charges for "
        "high-risk customers. It is not realized revenue loss; no currency is assumed."
    )
    if not report["scored_customers"]:
        st.info(
            "No predictions have been saved. Risk charts will appear after scoring."
        )
        return
    left, right = st.columns(2)
    with left:
        _plot(
            charts.distribution(
                report["probability_distribution"],
                title="Calibrated probability distribution",
            )
        )
        _plot(
            charts.risk_by_group(
                report["contract_distribution"], title="High-risk share by contract"
            )
        )
        _plot(
            charts.risk_by_group(
                report["internet_distribution"],
                title="High-risk share by internet service",
            )
        )
    with right:
        _plot(
            charts.distribution(
                report["class_distribution"], title="Predicted class distribution"
            )
        )
        _plot(
            charts.risk_by_group(
                report["tenure_distribution"], title="High-risk share by tenure"
            )
        )
    st.subheader("Priority customer queue")
    st.caption(
        "Sorted by latest calibrated probability. This is current risk, "
        "not a count of historical predictions."
    )
    rows = report["priority_customers"]
    st.dataframe(
        pd.DataFrame(rows)[
            [
                "customer_id",
                "churn_probability",
                "predicted_churn",
                "contract",
                "tenure",
                "monthly_charges",
                "predicted_at",
            ]
        ]
        if rows
        else pd.DataFrame(),
        width="stretch",
        hide_index=True,
    )
    previous, next_page = st.columns(2)
    if previous.button("Previous queue page", disabled=page == 0):
        st.session_state["priority_page"] = page - 1
        st.rerun()
    if next_page.button(
        "Next queue page", disabled=(page + 1) * 20 >= report["scored_customers"]
    ):
        st.session_state["priority_page"] = page + 1
        st.rerun()
    if rows:
        selected = st.selectbox(
            "Select a scored customer", [row["customer_id"] for row in rows]
        )
        if st.button("Use customer on other pages"):
            matched = next(row for row in rows if row["customer_id"] == selected)
            remember_selection(
                st.session_state,
                customer_id=selected,
                prediction_id=matched["prediction_id"],
                refresh_widgets=True,
            )
            st.success("Customer and latest prediction selected.")


def customer_explorer(client):
    st.title("Customer explorer")
    st.caption(
        "Browse customers in deterministic API pages. Filters below apply to "
        "the displayed page; ID lookup searches directly."
    )
    search_id = st.text_input("Find customer by exact ID", value="")
    if search_id:
        customer = _call(lambda: client.customer(search_id), missing_ok=True)
        if customer:
            st.dataframe(pd.DataFrame([customer]), width="stretch", hide_index=True)
            remember_selection(
                st.session_state,
                customer_id=customer["external_id"],
                refresh_widgets=True,
            )
        else:
            st.info("No customer found with that ID.")
    page = st.session_state.get("customer_page", 0)
    customers = _call(
        lambda: cached_read(
            st.session_state,
            f"customers:{page}",
            lambda: client.customers(
                limit=client.settings.page_size,
                offset=page * client.settings.page_size,
            ),
        )
    )
    if customers is None:
        return
    contract = st.selectbox(
        "Contract filter (current page)", ["All", *CATEGORIES["Contract"]]
    )
    tenure_cap = max(100, *(row["tenure"] for row in customers))
    min_tenure, max_tenure = st.slider(
        "Tenure in months (current page)", 0, tenure_cap, (0, tenure_cap)
    )
    risk_filter = st.selectbox(
        "Saved risk (current page)", ["All", "High risk", "Below threshold", "Unscored"]
    )
    visible = []
    for customer in customers:
        if contract != "All" and customer["Contract"] != contract:
            continue
        if not min_tenure <= customer["tenure"] <= max_tenure:
            continue
        history = _call(
            lambda customer_id=customer["external_id"]: cached_read(
                st.session_state,
                f"customer_history:{customer_id}",
                lambda: client.customer_predictions(customer_id, limit=1),
            )
        )
        if history is None:
            return
        latest = history[0] if history else None
        label = (
            "Unscored"
            if latest is None
            else ("High risk" if latest["predicted_churn"] else "Below threshold")
        )
        if risk_filter != "All" and risk_filter != label:
            continue
        visible.append(
            {
                "customer_id": customer["external_id"],
                "contract": customer["Contract"],
                "tenure": customer["tenure"],
                "internet_service": customer["InternetService"],
                "monthly_charges": customer["MonthlyCharges"],
                "saved_risk": label,
                "latest_probability": None
                if latest is None
                else latest["churn_probability"],
                "latest_prediction_id": None
                if latest is None
                else latest["prediction_id"],
            }
        )
    st.dataframe(pd.DataFrame(visible), width="stretch", hide_index=True)
    if not customers:
        st.info("No customers on this page.")
    elif not visible:
        st.info("No customers on this page match the filters.")
    prev, nxt = st.columns(2)
    if prev.button("Previous customer page", disabled=page == 0):
        st.session_state["customer_page"] = page - 1
        st.rerun()
    if nxt.button(
        "Next customer page", disabled=len(customers) < client.settings.page_size
    ):
        st.session_state["customer_page"] = page + 1
        st.rerun()
    st.divider()
    tab_create, tab_update = st.tabs(["Create customer", "Update customer"])
    with tab_create:
        with st.form("create_customer_form"):
            customer_id = st.text_input("New customer ID")
            fields = _customer_fields("create")
            submitted = st.form_submit_button("Create customer", type="primary")
        if submitted:
            payload = _call(
                lambda: validate_customer({"external_id": customer_id, **fields})
            )
            if payload and claim_submission(
                st.session_state, "create_customer", payload
            ):
                result = _call(lambda: client.create_customer(payload))
                if result:
                    invalidate_reads(st.session_state)
                    remember_selection(
                        st.session_state,
                        customer_id=result["external_id"],
                        refresh_widgets=True,
                    )
                    st.success(
                        "Customer created. Select the Prediction page to score them."
                    )
                else:
                    release_submission(st.session_state, "create_customer")
    with tab_update:
        selected_id = st.text_input(
            "Customer ID to update", value=st.session_state.get("customer_id", "")
        )
        if st.button("Load customer for editing") and selected_id:
            loaded = _call(lambda: client.customer(selected_id))
            if loaded:
                st.session_state["editing_customer"] = loaded
        loaded = st.session_state.get("editing_customer")
        if loaded:
            st.caption(
                f"Editing {loaded['external_id']}. Saved prediction snapshots "
                "stay unchanged."
            )
            with st.form(f"update_customer_form:{loaded['external_id']}"):
                fields = _customer_fields(f"update:{loaded['external_id']}", loaded)
                submitted = st.form_submit_button(
                    "Save customer changes", type="primary"
                )
            if submitted:
                payload = _call(
                    lambda: validate_customer(
                        {"external_id": loaded["external_id"], **fields}
                    )
                )
                if payload:
                    changed = {
                        name: value
                        for name, value in payload.items()
                        if name in PREDICTORS
                        and (
                            float(value) != float(loaded[name])
                            if name in {"MonthlyCharges", "TotalCharges"}
                            else value != loaded[name]
                        )
                    }
                    if not changed:
                        st.info("No fields changed.")
                    elif claim_submission(st.session_state, "update_customer", changed):
                        result = _call(
                            lambda: client.update_customer(
                                loaded["external_id"], changed
                            )
                        )
                        if result:
                            invalidate_reads(st.session_state)
                            st.session_state["editing_customer"] = result
                            st.success(
                                "Customer updated. Historical prediction snapshots "
                                "were preserved."
                            )
                        else:
                            release_submission(st.session_state, "update_customer")


def churn_prediction(client):
    st.title("Churn prediction")
    st.caption(
        "Scores use the frozen calibrated model and decision threshold. "
        "A prediction is saved only when submitted."
    )
    mode = st.radio(
        "Prediction input", ["Existing customer", "New customer"], horizontal=True
    )
    with st.form("single_prediction_form"):
        if mode == "Existing customer":
            customer_id = st.text_input(
                "Customer ID", value=st.session_state.get("customer_id", "")
            )
            fields = None
        else:
            customer_id = st.text_input("New customer ID")
            fields = _customer_fields("prediction:new")
        submitted = st.form_submit_button("Save prediction", type="primary")
    if submitted:
        payload = _call(
            lambda: (
                {"customer_id": customer_id.strip()}
                if fields is None
                else {
                    "customer": validate_customer(
                        {"external_id": customer_id, **fields}
                    )
                }
            )
        )
        if payload and claim_submission(st.session_state, "single_prediction", payload):
            result = _call(lambda: client.create_prediction(payload))
            if result:
                invalidate_reads(st.session_state)
                remember_selection(
                    st.session_state,
                    customer_id=result["customer_id"],
                    prediction_id=result["prediction_id"],
                    refresh_widgets=True,
                )
                st.session_state["last_prediction"] = result
                st.success("Prediction saved.")
            else:
                release_submission(st.session_state, "single_prediction")
    prediction = st.session_state.get("last_prediction")
    if prediction:
        view = prediction_view(prediction)
        left, right = st.columns([2, 1])
        with left:
            _plot(charts.probability_gauge(prediction))
        with right:
            st.metric("Predicted class", view["class_label"])
            st.metric("Frozen threshold", view["threshold"])
            st.write(view["interpretation"])
            st.caption(
                f"Prediction {prediction['prediction_id']} · model version "
                f"{prediction['model_version']} · {prediction['predicted_at']}"
            )
    st.divider()
    st.subheader("CSV batch prediction")
    st.caption(
        "Use synthetic data while testing. The API validates every row, then "
        "persists the entire batch atomically; any failure saves none of it."
    )
    st.download_button(
        "Download synthetic CSV template",
        synthetic_template(),
        file_name="synthetic_customers.csv",
        mime="text/csv",
    )
    with st.form("batch_prediction_form"):
        uploaded = st.file_uploader(
            "Upload customer CSV (maximum 1 MB, 100 rows)", type="csv"
        )
        batch_submit = st.form_submit_button("Validate and save batch")
    if batch_submit:
        if uploaded is None:
            st.error("Choose a CSV file first.")
        else:
            records = _call(
                lambda: parse_batch_csv(
                    uploaded.getvalue(), max_rows=client.settings.batch_limit
                )
            )
            if records and claim_submission(
                st.session_state, "batch_prediction", {"customers": records}
            ):
                result = _call(
                    lambda: client.batch_predictions(
                        [{"customer": row} for row in records]
                    )
                )
                if result:
                    invalidate_reads(st.session_state)
                    st.session_state["batch_result"] = result
                    st.success(f"Saved {result['count']} predictions atomically.")
                else:
                    release_submission(st.session_state, "batch_prediction")
    result = st.session_state.get("batch_result")
    if result:
        frame = pd.DataFrame(result["predictions"])
        st.dataframe(frame, width="stretch", hide_index=True)
        st.metric("Batch records saved", result["count"])
        st.download_button(
            "Export prediction results as CSV",
            frame.to_csv(index=False).encode(),
            file_name="batch_predictions.csv",
            mime="text/csv",
        )


def risk_explainability(client):
    st.title("Risk explainability")
    st.caption(
        "Explanations are bound to the saved prediction snapshot, even if "
        "customer attributes changed later."
    )
    prediction_id = st.text_input(
        "Persisted prediction ID",
        value=st.session_state.get("prediction_id", ""),
        key="explanation_prediction_id",
    )
    load, generate = st.columns(2)
    if load.button("Load saved explanation") and prediction_id:
        result = _call(lambda: client.explanation(prediction_id), missing_ok=True)
        if result:
            st.session_state["explanation"] = result
            remember_selection(st.session_state, prediction_id=prediction_id)
        else:
            st.info(
                "No matching saved explanation was found. Generate one "
                "explicitly if needed."
            )
    if generate.button("Generate explanation", type="primary") and prediction_id:
        if claim_submission(
            st.session_state, "explanation", {"prediction_id": prediction_id}
        ):
            result = _call(lambda: client.create_explanation(prediction_id))
            if result:
                st.session_state["explanation"] = result
                remember_selection(st.session_state, prediction_id=prediction_id)
                st.success("Explanation saved or reused.")
            else:
                release_submission(st.session_state, "explanation")
    explanation = st.session_state.get("explanation")
    if not explanation or explanation["prediction_id"] != prediction_id:
        st.info("Choose a prediction and load or generate its explanation.")
        return
    st.metric(
        "Calibrated churn probability",
        probability(explanation["calibrated_churn_probability"]),
    )
    stats = st.columns(3)
    stats[0].metric("Base raw margin", f"{explanation['base_value']:.3f}")
    stats[1].metric("Final raw margin", f"{explanation['raw_prediction_margin']:.3f}")
    stats[2].metric("Additivity residual", f"{explanation['additivity_residual']:.2g}")
    _plot(charts.shap_waterfall(explanation))
    _plot(charts.shap_ranking(explanation))
    positive, negative = st.columns(2)
    positive.write("**Factors raising the raw score**")
    positive.dataframe(
        pd.DataFrame(explanation["top_risk_increasing"]),
        width="stretch",
        hide_index=True,
    )
    negative.write("**Factors lowering the raw score**")
    negative.dataframe(
        pd.DataFrame(explanation["top_risk_decreasing"]),
        width="stretch",
        hide_index=True,
    )
    st.info(
        "SHAP values shift the raw XGBoost log-odds margin. They are not "
        "calibrated probability-point changes or causal effects."
    )


def retention_actions(client):
    st.title("Retention actions")
    st.caption(
        "Review saved recommendations. No intervention is executed by this dashboard."
    )
    prediction_id = st.text_input(
        "Persisted prediction ID",
        value=st.session_state.get("prediction_id", ""),
        key="action_prediction_id",
    )
    if st.button("Load recommendation history") and prediction_id:
        result = _call(lambda: client.recommendations(prediction_id, limit=50))
        if result:
            st.session_state["recommendation_history"] = (prediction_id, result)
    history = st.session_state.get("recommendation_history")
    if history and history[0] == prediction_id:
        items = history[1]["recommendations"]
        if not items:
            st.info("No recommendations are saved for this prediction.")
        for item in items:
            recommendation = item["recommendation"]
            source = {
                "rules": "Deterministic rule",
                "llm": "LLM selection",
                "fallback": "Labelled fallback",
            }[item["generation_source"]]
            with st.container(border=True):
                st.subheader(recommendation["action_id"].replace("_", " ").title())
                st.caption(
                    f"{source} · {item['created_at'] or 'time unavailable'} · "
                    f"recommendation {item['recommendation_id']}"
                )
                st.write(recommendation["summary"])
                st.write("**Rationale:**", recommendation["rationale"])
                st.write("**Evidence:**", ", ".join(recommendation["evidence_refs"]))
                st.write(
                    "**Human approval required:**",
                    "Yes" if recommendation["human_approval_required"] else "No",
                )
                st.caption(
                    f"Prompt {item['prompt_version']} · policy "
                    f"{item['policy_version']} · rendering "
                    f"{recommendation.get('rendering_version') or 'unknown'}"
                )
                st.caption(recommendation["limitations"])
    else:
        st.info("Choose a prediction and load its saved recommendation history.")
    st.divider()
    if not client.settings.enable_recommendations:
        st.info(
            "Manual generation is disabled. The project owner must set "
            "DASHBOARD_ENABLE_RECOMMENDATIONS=true to enable it."
        )
        return
    st.warning(
        "Manual generation may contact the configured provider. Confirm the "
        "prediction has a saved explanation before proceeding."
    )
    with st.form("manual_recommendation_form"):
        confirmed = st.checkbox(
            "I understand this explicitly generates a recommendation"
        )
        generate = st.form_submit_button(
            "Generate recommendation", disabled=not prediction_id
        )
    if generate and confirmed:
        if claim_submission(
            st.session_state, "recommendation", {"prediction_id": prediction_id}
        ):
            result = _call(lambda: client.create_recommendation(prediction_id))
            if result:
                st.session_state["recommendation_history"] = (
                    prediction_id,
                    client.recommendations(prediction_id, limit=50),
                )
                st.success(
                    "Recommendation saved or reused. Review its source and "
                    "approval requirement."
                )
            else:
                release_submission(st.session_state, "recommendation")


def model_performance(client):
    st.title("Model performance")
    st.caption(
        "Approved aggregate evaluation metrics from the frozen model card, "
        "served by FastAPI."
    )
    info = _call(client.model_info)
    if info is None:
        return
    metrics = info["evaluation_metrics"]
    labels = [
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average precision"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    cells = st.columns(3)
    for index, (key, label) in enumerate(labels):
        if key in metrics:
            cells[index % 3].metric(label, f"{metrics[key]:.3f}")
    st.metric("Frozen decision threshold", probability(info["threshold"]))
    st.write(
        f"**Registered model:** {info['model_name']} · version {info['model_version']}"
    )
    st.write("**Calibration:** sigmoid")
    st.caption(
        "Precision and recall reflect the approved held-out evaluation at the "
        "frozen threshold. Changing the threshold would change that trade-off; "
        "this dashboard keeps it fixed."
    )
    st.info(
        "Confusion matrix, ROC/PR curves, and evaluation sample size are omitted "
        "because the current API does not provide approved chart data or a sample "
        "count. No held-out rows are read or recomputed here."
    )
    st.caption(
        "Limitations: predicted risk is not observed churn; performance can shift "
        "with changing customer populations, and model explanations are "
        "associative rather than causal."
    )


def model_monitoring(client):
    """Present only sanitized, previously generated monitoring data."""
    import pandas as pd
    import plotly.graph_objects as go

    st.title("Model monitoring")
    st.caption(
        "Frozen model population, prediction, and API monitoring. "
        "Reports are generated by the CLI."
    )
    status = _call(client.monitoring_status)
    if status is None:
        st.warning("Monitoring API unavailable.")
        return
    if not status["available"]:
        st.info(
            "No production monitoring report is available yet. Run the monitoring CLI."
        )
        return
    st.metric("Monitoring state", status["state"])
    st.caption(
        f"Last report: {status['last_report_at']} · "
        f"{status['unique_customers']} of "
        f"{status['minimum_unique_customers']} required unique customers"
    )
    response = _call(client.monitoring_latest)
    if response is None or not response["available"]:
        return
    report = response["report"]
    if report["state"] == "INSUFFICIENT_DATA":
        st.warning("Sample is insufficient for feature drift conclusions.")
    cols = st.columns(3)
    cols[0].metric("Prediction events", report["current"]["total_prediction_events"])
    cols[1].metric("Unique customers", report["current"]["unique_customers"])
    cols[2].metric(
        "Prediction PSI",
        f"{report['prediction']['psi']:.3f}"
        if report["prediction"]["psi"] is not None
        else "Unavailable",
    )
    st.subheader("Alerts")
    if report["alerts"]:
        st.dataframe(
            pd.DataFrame(report["alerts"]), use_container_width=True, hide_index=True
        )
    else:
        st.success("No alerts in the latest report.")
    st.subheader("Feature drift")
    if report["features"]:
        st.dataframe(
            pd.DataFrame(report["features"]), use_container_width=True, hide_index=True
        )
    else:
        st.info("Feature tests will appear when the sample requirement is met.")
    histogram = report["prediction"]["histogram"]
    if histogram:
        bins = histogram["bins"]
        labels = [f"{bins[i]:.1f}–{bins[i + 1]:.1f}" for i in range(len(bins) - 1)]
        fig = go.Figure()
        fig.add_bar(
            x=labels, y=histogram["reference_pct"], name="Development reference"
        )
        fig.add_bar(x=labels, y=histogram["current_pct"], name="Current predictions")
        fig.update_layout(
            barmode="group",
            xaxis_title="Calibrated churn probability",
            yaxis_title="Share of customers (%)",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Operational metrics")
    st.dataframe(
        pd.DataFrame.from_dict(report["operational"], orient="index"),
        use_container_width=True,
    )
    st.info(
        "Observed model performance is unavailable: no matched "
        "post-prediction outcomes are stored."
    )
    st.caption(
        "Drift indicates distribution change; it does not establish causality "
        "or measured model degradation. The reference scores are in-sample."
    )
