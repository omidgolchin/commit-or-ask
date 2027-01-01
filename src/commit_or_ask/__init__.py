"""Commit-or-ask: a priced gate between candidate scores and acting.

Public names are loaded lazily (PEP 562): importing this package
imports no submodule, so ``import commit_or_ask`` stays cheap and
``from commit_or_ask import Gate`` loads only the submodule that
defines Gate. Submodules themselves (``commit_or_ask.gate`` and
friends) are reachable as attributes too, and load on first use.

No silent prices (0.9.0, breaking): every priced door requires
its costs explicitly, or ``illustrative_prices=True`` to use the
old defaults (e.g. ``cost_ratio=20``) labelled as assumed in
every verdict/output (``illustrative_prices``/``prices_assumed``).
"""

from importlib import import_module as _import_module

# Not `from typing import TYPE_CHECKING`: importing typing costs
# more than the rest of this module put together, which would
# defeat the lazy loading. Type checkers still read the imports
# under `if TYPE_CHECKING:` below.
TYPE_CHECKING = False

__version__ = "0.11.0"

# name -> submodule that defines it. Every public name lives in
# exactly one submodule; __all__ is built from this table.
_LAZY = {
    # adapters.py
    "cost_worksheet": "adapters",
    "from_dataframe": "adapters",
    "from_jsonl": "adapters",
    "from_label_scores": "adapters",
    "from_predict_proba": "adapters",
    "from_proba": "adapters",
    "from_topk": "adapters",
    "grouped_split": "adapters",
    "rank_label_next": "adapters",
    # gate.py
    "AdapterResult": "gate",
    "DISCRIMINATION_MIN_AUROC": "gate",
    "Decision": "gate",
    "EscalationGate": "gate",
    "Gate": "gate",
    "KNOWN_WRONG": "gate",
    "apply_temperature": "gate",
    "auroc": "gate",
    "check_scores": "gate",
    "clarification_question": "gate",
    "confidence": "gate",
    "evaluate": "gate",
    "fit_temperature": "gate",
    "group_report": "gate",
    "n_for_selective_risk": "gate",
    "n_for_wrong_commit_reduction": "gate",
    "read_logged_scores": "gate",
    "risk_coverage": "gate",
    "score_discrimination_check": "gate",
    "shift_check": "gate",
    "signals": "gate",
    "to_probabilities": "gate",
    "write_logged_scores": "gate",
    # readiness.py
    "model_check": "readiness",
    # compare.py
    "compare_signals": "compare",
    # report.py
    "build_report": "report",
    "markdown_report": "report",
    # shadow.py
    "ShadowGate": "shadow",
    # partial.py
    "export_review_queue": "partial",
    "flag_cases": "partial",
    "quick_report": "partial",
    "review_queue": "partial",
    "triage": "partial",
    "uncertainty_curve": "partial",
    "wrap_predict": "partial",
    # assurance.py
    "ASSURANCE_CAVEAT": "assurance",
    "apply_recalibrator": "assurance",
    "aurc_report": "assurance",
    "break_even_prices": "assurance",
    "certified_threshold": "assurance",
    "crc_threshold": "assurance",
    "recalibrate": "assurance",
    "sensitivity_curves": "assurance",
    # audit.py
    "AUDIT_CAVEAT": "audit",
    "assurance_sample": "audit",
    "audit_scalar_log": "audit",
    "expected_loss_queue": "audit",
    "from_scalar_log": "audit",
    "markdown_audit_report": "audit",
    "threshold_decision_record": "audit",
    "track_overturns": "audit",
    # spine.py
    "Case": "spine",
    "DECISION_ACTIONS": "spine",
    "EarnedBar": "spine",
    "as_decision": "spine",
    "best_threshold": "spine",
    "calibration_race": "spine",
    "case_from_row": "spine",
    "cases_from_adapter_result": "spine",
    "cases_from_rows": "spine",
    "cases_to_arrays": "spine",
    "earned_verdict": "spine",
    "gate_from_dict": "spine",
    "gate_from_json": "spine",
    "gate_to_dict": "spine",
    "gate_to_json": "spine",
    "priced_queue": "spine",
    "threshold_sweep": "spine",
}

_SUBMODULES = frozenset(_LAZY.values()) | {"cli"}

# Names that moved to the separate commit-or-ask-labs package in 0.11.
# They still work from here, with a warning, when that is installed.
_MOVED_TO_LABS = frozenset((
    "ACTIONS", "ACTION_CAVEAT", "ACTION_TIERS", "ANOMALY_CAVEAT",
    "ANOMALY_KINDS", "ActionCase", "ActionDecision", "ActionGate",
    "BlackBoxSampler", "CASCADE_CAVEAT", "CascadeCase", "CascadeDecision",
    "CascadeGate", "DAMAGE_PREREQUISITE", "EarnedPenalty", "Episode",
    "Expert", "FUSION_METHODS", "FusionResult", "GROUP_CAVEAT",
    "INTEROP_CAVEAT", "LiveMonitor", "OUTER_CAVEAT", "PACING_CAVEAT",
    "PACING_STRATEGIES", "PERTURBATION_KINDS", "PacingCase",
    "PredictionSetResult", "QueuePolicy", "REFERRAL_CAVEAT",
    "REGRESSION_CAVEAT", "REGRESSION_MIN_SPEARMAN", "REGRESSION_SIGNALS",
    "REQUIREMENTS_CAVEAT", "RegressionCase", "RegressionDecision",
    "RegressionGate", "ReliabilityWeights", "RequirementCase",
    "RequirementGate", "SCREENING_CAVEAT", "SET_LOSSES", "SET_SIGNALS",
    "SMALL_CANDIDATE_MAX", "SMALL_CANDIDATE_POLICIES", "STRENGTH_LADDER",
    "SampleResult", "ScreenCandidate", "ScreeningGate", "ScreeningSession",
    "SequentialGate", "SetCase", "SetDecision", "SetGate", "Step",
    "TEAMS_CAVEAT", "TradespaceCandidate", "action",
    "active_learning_indices", "age_gradient_test", "age_report",
    "agreement_signal", "anomaly", "anomaly_flags", "apply_calibrator",
    "apply_disagreement", "apply_platt", "ask_rate_report",
    "assign_experts", "attach_explanations", "batch_evsi",
    "binomial_lower_bound", "calibrate_anomaly_thresholds",
    "calibrate_perturbation", "calibration_report", "candidate_log_rows",
    "candidates_from_ax_predictions", "candidates_from_botorch_posterior",
    "candidates_from_covariance", "candidates_from_posterior",
    "candidates_from_skopt_gp", "cascade", "cases_from_candidate_log",
    "compare_acquisition_to_voi", "compare_ask_vs_test",
    "compare_policies_simulated", "congestion_price",
    "congestion_priced_queue", "correct_later_decision", "decay_weight",
    "design_ask", "disagreement_report", "disagreement_triage",
    "drift_diagnosis", "drift_verdict", "earned_penalty",
    "estimate_expert_reliability", "evaluate_action", "evaluate_cascade",
    "evaluate_correct_later", "evaluate_group_gate", "evaluate_inspection",
    "evaluate_pacing", "evaluate_regression", "evaluate_screening",
    "evaluate_sequential", "evaluate_setvalued", "fit_group_thresholds",
    "fit_platt", "from_action_logs", "from_agreement",
    "from_candidate_log", "from_conformal_pvalues", "from_deferral_scores",
    "from_detection_log", "from_evaluation_scores", "from_pred_sigma",
    "from_prediction_intervals", "from_prediction_sets",
    "from_ranked_sets", "from_rejection_mask", "fuse_sources", "groups",
    "inspection_band", "inspection_decisions", "interop",
    "intervention_budget", "latent_to_episodes", "make_episode",
    "make_latent_episodes", "make_perturbation", "marginal_value_of_test",
    "markdown_age_report", "markdown_anomaly_report",
    "markdown_perturbation_report", "materials_decisions",
    "min_positives_to_certify", "modal_query_strategy", "multisource",
    "net_delta_l", "outer", "pacing", "pacing_plan", "period_shift_alarm",
    "perturb", "perturbation_levels", "rank_by_text_uncertainty",
    "recalibration_plan", "referral", "regression", "reliability_weights",
    "requirement_clarification", "requirements", "route_to_expert",
    "scorefree", "screening", "select_batch", "select_tradespace",
    "sequential", "sequential_screen", "set_is_wrong", "set_signals",
    "setvalued", "should_stop", "sigma_validity_check", "simulate_policy",
    "stale_triage", "staleness", "standards_mapping", "teams",
    "text_signals", "threshold_semantics_table", "translate_threshold",
    "triage_anomalies", "triage_setvalued", "vagueness_scan",
    "value_of_test", "write_candidate_log",
))


def __getattr__(name):
    submodule = _LAZY.get(name)
    if submodule is not None:
        value = getattr(_import_module("." + submodule, __name__), name)
        globals()[name] = value  # cache: next access is direct
        return value
    if name in _SUBMODULES:
        return _import_module("." + name, __name__)
    if name in _MOVED_TO_LABS:
        return _from_labs(name)
    raise AttributeError(
        "module %r has no attribute %r" % (__name__, name))


def _from_labs(name):
    try:
        labs = _import_module("commit_or_ask_labs")
    except ModuleNotFoundError as error:
        if error.name != "commit_or_ask_labs":
            raise
        # ImportError, not AttributeError: `from commit_or_ask import X`
        # replaces an AttributeError's text with its own.
        raise ImportError(
            "%s moved to the separate package commit-or-ask-labs in "
            "0.11; install that and import it from commit_or_ask_labs"
            % name) from None
    import warnings
    warnings.warn(
        "%s moved to commit_or_ask_labs in 0.11; importing it from "
        "commit_or_ask stops working in 1.0" % name,
        DeprecationWarning, stacklevel=3)
    return getattr(labs, name)


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)


__all__ = sorted(_LAZY)

if TYPE_CHECKING:
    from .adapters import (
        cost_worksheet, from_dataframe, from_jsonl, from_label_scores,
        from_predict_proba, from_proba, from_topk, grouped_split,
        rank_label_next,
    )
    from .gate import (
        AdapterResult, DISCRIMINATION_MIN_AUROC, Decision, EscalationGate,
        Gate, KNOWN_WRONG, apply_temperature, auroc, check_scores,
        clarification_question, confidence, evaluate, fit_temperature,
        group_report, n_for_selective_risk, n_for_wrong_commit_reduction,
        read_logged_scores, risk_coverage, score_discrimination_check,
        shift_check, signals, to_probabilities, write_logged_scores,
    )
    from .compare import (
        compare_signals,
    )
    from .report import (
        build_report, markdown_report,
    )
    from .shadow import (
        ShadowGate,
    )
    from .partial import (
        export_review_queue, flag_cases, quick_report, review_queue,
        triage, uncertainty_curve, wrap_predict,
    )
    from .assurance import (
        ASSURANCE_CAVEAT, apply_recalibrator, aurc_report,
        break_even_prices, certified_threshold, crc_threshold, recalibrate,
        sensitivity_curves,
    )
    from .audit import (
        AUDIT_CAVEAT, assurance_sample, audit_scalar_log,
        expected_loss_queue, from_scalar_log, markdown_audit_report,
        threshold_decision_record, track_overturns,
    )
    from .spine import (
        Case, DECISION_ACTIONS, EarnedBar, as_decision, best_threshold,
        calibration_race, case_from_row, cases_from_adapter_result,
        cases_from_rows, cases_to_arrays, earned_verdict, gate_from_dict,
        gate_from_json, gate_to_dict, gate_to_json, priced_queue,
        threshold_sweep,
    )
