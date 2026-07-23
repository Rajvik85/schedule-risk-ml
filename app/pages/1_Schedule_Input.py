"""Upload, map, generate, validate, and restore schedules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.page_shell import bundled_model, page_header, setup_page  # noqa: E402
from app.ui_components import (  # noqa: E402
    footer,
    persist_session_artifacts,
    render_error,
    restore_artifact_zip,
)
from schedule_risk.exceptions import ScheduleRiskError  # noqa: E402
from schedule_risk.model import train_and_save  # noqa: E402
from schedule_risk.schedule_generator import generate_live_schedule  # noqa: E402
from schedule_risk.validation import (  # noqa: E402
    CANONICAL_REQUIRED_COLUMNS,
    apply_column_mapping,
    coerce_canonical_types,
    mapping_profile_json,
    read_schedule_bytes,
    suggest_column_mapping,
    validate_schedule,
    validate_upload,
)


def _load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return coerce_canonical_types(frame)[0]


def _accept_schedule(frame: pd.DataFrame) -> None:
    st.session_state.schedule = frame
    st.session_state.risk_register = None
    st.session_state.simulation = None
    st.session_state.mitigation_plans = []
    persist_session_artifacts()


def _validation_view(result: object) -> None:
    if result.is_valid:
        st.success("Schedule accepted by schema and network-logic validation.")
        for check in result.passed_checks:
            st.markdown(f"✅ {check}")
    else:
        st.error(
            f"{len(result.errors)} blocking issue(s) found. "
            "Nothing has been loaded yet."
        )
        st.dataframe(
            result.issues_frame(),
            hide_index=True,
            use_container_width=True,
        )


def main() -> None:
    """Render the complete input receiver."""

    config = setup_page("Schedule Input", "📥")
    page_header(
        "1 · Input receiver",
        "Bring a schedule in safely.",
        "Map real-world headers, parse mixed dates, validate network logic, or load "
        "the synthetic demo. The model is selected independently below.",
    )
    try:
        with st.expander("Restore results after a browser/server restart"):
            recovery = st.file_uploader(
                "Previously exported recovery ZIP",
                type=["zip"],
                key="recovery_bundle",
                help="Only Schedule Risk ML recovery bundles are accepted.",
            )
            if recovery and st.button("Restore recovery bundle"):
                restored = restore_artifact_zip(recovery.getvalue())
                st.success(f"Restored: {', '.join(restored) or 'session metadata'}.")

        template_bytes = (ROOT / "data" / "template.csv").read_bytes()
        st.download_button(
            "Download canonical CSV template",
            template_bytes,
            file_name="schedule-upload-template.csv",
            mime="text/csv",
        )
        upload_tab, generate_tab, demo_tab = st.tabs(
            ["Upload CSV/XLSX", "Generate synthetic", "Demo one-click"]
        )
        with upload_tab:
            uploaded = st.file_uploader(
                "Live schedule file",
                type=["csv", "xlsx"],
                help=(
                    f"CSV/XLSX only, max {config['uploads']['max_file_mb']} MB and "
                    f"{config['uploads']['max_rows']:,} rows."
                ),
            )
            if uploaded is None:
                st.info(
                    "Upload a schedule to start mapping. Files are processed in this "
                    "browser session and never written to shared project data."
                )
            else:
                safe_name = validate_upload(
                    filename=uploaded.name,
                    content_type=uploaded.type,
                    size_bytes=uploaded.size,
                    max_file_mb=config["uploads"]["max_file_mb"],
                    allowed_extensions=config["uploads"]["allowed_extensions"],
                    allowed_content_types=config["uploads"]["allowed_content_types"],
                )
                source = read_schedule_bytes(uploaded.getvalue(), safe_name)
                st.caption(
                    f"{safe_name} · {len(source):,} rows · "
                    f"{len(source.columns)} columns"
                )
                suggestions = suggest_column_mapping(
                    [str(column) for column in source.columns]
                )
                profile_upload = st.file_uploader(
                    "Optional mapping profile JSON",
                    type=["json"],
                    key="mapping_profile_upload",
                )
                if profile_upload:
                    profile = json.loads(profile_upload.getvalue())
                    for canonical, source_column in profile.get("mapping", {}).items():
                        if canonical in suggestions and source_column in source.columns:
                            suggestions[canonical] = source_column
                st.markdown("#### Confirm column mapping")
                st.caption(
                    "Suggestions use header similarity only. Confirm every field "
                    "before validation."
                )
                options = ["— Not mapped —", *map(str, source.columns)]
                mapping: dict[str, str | None] = {}
                with st.form("column_mapping"):
                    mapping_columns = st.columns(3)
                    for index, canonical in enumerate(CANONICAL_REQUIRED_COLUMNS):
                        suggestion = suggestions.get(canonical)
                        default_index = (
                            options.index(suggestion) if suggestion in options else 0
                        )
                        selected = mapping_columns[index % 3].selectbox(
                            canonical,
                            options,
                            index=default_index,
                            key=f"map_{canonical}",
                        )
                        mapping[canonical] = (
                            None if selected == "— Not mapped —" else selected
                        )
                    profile_name = st.text_input(
                        "Mapping profile name",
                        value="planner-export",
                    )
                    validate_clicked = st.form_submit_button(
                        "Apply mapping & validate",
                        type="primary",
                        use_container_width=True,
                    )
                st.download_button(
                    "Save this mapping profile",
                    mapping_profile_json(profile_name, mapping),
                    file_name=f"{profile_name or 'mapping'}.json",
                    mime="application/json",
                )
                if validate_clicked:
                    mapped = apply_column_mapping(source, mapping)
                    mapped, warnings = coerce_canonical_types(mapped)
                    result = validate_schedule(
                        mapped,
                        max_rows=config["uploads"]["max_rows"],
                    )
                    for warning in warnings:
                        st.warning(warning)
                    st.session_state.mapped_candidate = mapped
                    st.session_state.mapping_validation = result
                if "mapping_validation" in st.session_state:
                    result = st.session_state.mapping_validation
                    _validation_view(result)
                    if result.is_valid and st.button(
                        "Use validated schedule",
                        type="primary",
                    ):
                        _accept_schedule(st.session_state.mapped_candidate)
                        st.success("Schedule loaded. Continue to Network Overview.")

        with generate_tab:
            with st.form("generate_schedule"):
                activity_count = st.slider(
                    "Activity count",
                    min_value=100,
                    max_value=3000,
                    value=800,
                    step=50,
                    help=(
                        "Above 3,000 activities the UI automatically reduces "
                        "simulations."
                    ),
                )
                severity = st.slider(
                    "Delay severity",
                    min_value=0.5,
                    max_value=2.0,
                    value=1.0,
                    step=0.1,
                    help=(
                        "Scales observed synthetic status slippage, not model "
                        "outcomes."
                    ),
                )
                seed = st.number_input(
                    "Seed",
                    min_value=1,
                    max_value=999_999,
                    value=int(config["seed"]),
                )
                weak = st.toggle(
                    "Enable weak-contractor pattern",
                    value=True,
                    help="Makes Orion Industrial systematically less reliable.",
                )
                generated = st.form_submit_button(
                    "Generate & validate",
                    type="primary",
                    use_container_width=True,
                )
            if generated:
                with st.spinner("Building the logical EPC precedence network…"):
                    schedule = generate_live_schedule(
                        activity_count=activity_count,
                        seed=int(seed),
                        delay_severity=severity,
                        weak_contractor=weak,
                    )
                    result = validate_schedule(
                        schedule,
                        max_rows=config["uploads"]["max_rows"],
                    )
                    _validation_view(result)
                    if result.is_valid:
                        _accept_schedule(schedule)
                        st.success("Generated schedule loaded.")

        with demo_tab:
            st.markdown(
                """
                The bundled demo is an 800-activity in-progress EPC project with one
                connected start/finish, FS/SS/FF logic, float, contractor exposure,
                procurement, weather, and status through a synthetic data date.
                """
            )
            if st.button(
                "Load bundled demo schedule",
                type="primary",
                use_container_width=True,
            ):
                schedule = _load_csv(ROOT / "data" / "sample_schedule.csv")
                result = validate_schedule(
                    schedule,
                    max_rows=config["uploads"]["max_rows"],
                )
                _validation_view(result)
                if result.is_valid:
                    _accept_schedule(schedule)
                    st.success("Demo schedule loaded.")

        st.divider()
        st.markdown("## Model")
        model_choice = st.radio(
            "Model source",
            ["Use bundled pre-trained model", "Retrain from historical data"],
            horizontal=True,
        )
        if model_choice == "Use bundled pre-trained model":
            if st.button("Confirm bundled model", use_container_width=True):
                bundle = bundled_model(str(ROOT / "models" / "model_bundle.joblib"))
                st.session_state.model_bundle = bundle
                st.session_state.model_ready = True
                classifier_metrics = bundle["metadata"]["classifier_metrics"]
                regressor_metrics = bundle["metadata"]["regressor_metrics"]
                st.success(
                    "Bundled grouped-CV model loaded. "
                    f"Holdout ROC-AUC {classifier_metrics['roc_auc']:.3f}; "
                    f"regression MAE {regressor_metrics['mae']:.2f} days."
                )
        else:
            st.warning(
                "Retraining is optional. The two holdout projects remain isolated and "
                "are touched once after grouped tuning."
            )
            if st.button("Retrain from synthetic history", type="primary"):
                progress = st.progress(0, text="Preparing history…")

                def update(value: float, message: str) -> None:
                    progress.progress(int(value * 100), text=message)

                history = pd.read_csv(ROOT / "data" / "sample_history.csv")
                bundle = train_and_save(
                    history,
                    path=Path(st.session_state.artifact_dir)
                    / "session_model_bundle.joblib",
                    config=config,
                    progress_callback=update,
                )
                st.session_state.model_bundle = bundle
                st.session_state.model_ready = True
                classifier_metrics = bundle["metadata"]["classifier_metrics"]
                regressor_metrics = bundle["metadata"]["regressor_metrics"]
                st.success(
                    f"Retrained. Holdout F1 {classifier_metrics['f1']:.3f}; "
                    f"MAE {regressor_metrics['mae']:.2f} days."
                )
        footer()
    except (
        ScheduleRiskError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        render_error(exc, "check the file, mapping, or recovery bundle and try again")


main()
