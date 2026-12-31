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

__version__ = "0.10.0"

# name -> submodule that defines it. Every public name lives in
# exactly one submodule; keep this table and __all__ in step.
_LAZY = {
    # adapters.py
    "cost_worksheet": "adapters", "from_dataframe": "adapters",
    "from_jsonl": "adapters", "from_predict_proba": "adapters",
    "from_topk": "adapters", "grouped_split": "adapters",
    "rank_label_next": "adapters",
    "from_label_scores": "adapters", "from_proba": "adapters",
    # gate.py
    "KNOWN_WRONG": "gate", "AdapterResult": "gate",
    "apply_temperature": "gate", "fit_temperature": "gate",
    "write_logged_scores": "gate", "Decision": "gate",
    "EscalationGate": "gate", "Gate": "gate", "auroc": "gate",
    "check_scores": "gate", "clarification_question": "gate",
    "confidence": "gate", "evaluate": "gate", "group_report": "gate",
    "n_for_selective_risk": "gate", "n_for_wrong_commit_reduction": "gate",
    "read_logged_scores": "gate", "risk_coverage": "gate",
    "shift_check": "gate", "signals": "gate", "to_probabilities": "gate",
    "score_discrimination_check": "gate",
    "DISCRIMINATION_MIN_AUROC": "gate",
    # compare.py
    "compare_signals": "compare",
    # report.py
    "build_report": "report", "markdown_report": "report",
    # sequential.py
    "Episode": "sequential", "SequentialGate": "sequential",
    "Step": "sequential", "compare_policies_simulated": "sequential",
    "evaluate_sequential": "sequential",
    "DAMAGE_PREREQUISITE": "sequential",
    "latent_to_episodes": "sequential", "make_episode": "sequential",
    "make_latent_episodes": "sequential", "simulate_policy": "sequential",
    # shadow.py
    "ShadowGate": "shadow",
    # scorefree.py
    "BlackBoxSampler": "scorefree", "SampleResult": "scorefree",
    "agreement_signal": "scorefree", "from_agreement": "scorefree",
    "net_delta_l": "scorefree", "rank_by_text_uncertainty": "scorefree",
    "text_signals": "scorefree",
    # perturb.py
    "PERTURBATION_KINDS": "perturb", "STRENGTH_LADDER": "perturb",
    "calibrate_perturbation": "perturb", "make_perturbation": "perturb",
    "markdown_perturbation_report": "perturb",
    "perturbation_levels": "perturb",
    # setvalued.py
    "SET_LOSSES": "setvalued", "SET_SIGNALS": "setvalued",
    "SetCase": "setvalued", "SetDecision": "setvalued",
    "SetGate": "setvalued", "evaluate_setvalued": "setvalued",
    "from_ranked_sets": "setvalued", "set_is_wrong": "setvalued",
    "set_signals": "setvalued", "triage_setvalued": "setvalued",
    # multisource.py
    "FUSION_METHODS": "multisource", "EarnedPenalty": "multisource",
    "FusionResult": "multisource", "ReliabilityWeights": "multisource",
    "apply_disagreement": "multisource",
    "disagreement_report": "multisource",
    "disagreement_triage": "multisource", "earned_penalty": "multisource",
    "fuse_sources": "multisource", "reliability_weights": "multisource",
    # staleness.py
    "age_gradient_test": "staleness", "age_report": "staleness",
    "age_weighted_cases": "staleness", "decay_weight": "staleness",
    "drift_diagnosis": "staleness",
    "gated_age_weighted_cases": "staleness",
    "markdown_age_report": "staleness", "period_shift_alarm": "staleness",
    "recalibration_plan": "staleness", "stale_triage": "staleness",
    # anomaly.py
    "ANOMALY_CAVEAT": "anomaly", "ANOMALY_KINDS": "anomaly",
    "SMALL_CANDIDATE_MAX": "anomaly",
    "SMALL_CANDIDATE_POLICIES": "anomaly", "anomaly_flags": "anomaly",
    "calibrate_anomaly_thresholds": "anomaly",
    "markdown_anomaly_report": "anomaly", "triage_anomalies": "anomaly",
    # action.py
    "ACTION_CAVEAT": "action", "ACTION_TIERS": "action",
    "ACTIONS": "action", "ActionCase": "action",
    "ActionDecision": "action", "ActionGate": "action",
    "calibration_report": "action", "evaluate_action": "action",
    "from_action_logs": "action",
    # screening.py
    "SCREENING_CAVEAT": "screening", "ScreenCandidate": "screening",
    "ScreeningSession": "screening", "batch_evsi": "screening",
    "candidates_from_ax_predictions": "screening",
    "candidates_from_botorch_posterior": "screening",
    "candidates_from_covariance": "screening",
    "candidates_from_posterior": "screening",
    "candidates_from_skopt_gp": "screening",
    "compare_acquisition_to_voi": "screening",
    "compare_ask_vs_test": "screening", "evaluate_screening": "screening",
    "marginal_value_of_test": "screening", "select_batch": "screening",
    "sequential_screen": "screening", "should_stop": "screening",
    "value_of_test": "screening",
    # requirements.py
    "REQUIREMENTS_CAVEAT": "requirements",
    "RequirementCase": "requirements", "RequirementGate": "requirements",
    "TradespaceCandidate": "requirements",
    "requirement_clarification": "requirements",
    "select_tradespace": "requirements",
    "standards_mapping": "requirements", "vagueness_scan": "requirements",
    # groups.py
    "GROUP_CAVEAT": "groups", "evaluate_group_gate": "groups",
    "fit_group_thresholds": "groups",
    # referral.py
    "REFERRAL_CAVEAT": "referral", "ScreeningGate": "referral",
    "apply_platt": "referral", "binomial_lower_bound": "referral",
    "fit_platt": "referral", "min_positives_to_certify": "referral",
    # partial.py
    "export_review_queue": "partial", "flag_cases": "partial",
    "quick_report": "partial", "review_queue": "partial",
    "triage": "partial", "uncertainty_curve": "partial",
    "wrap_predict": "partial",
    # interop.py
    "INTEROP_CAVEAT": "interop",
    "PredictionSetResult": "interop",
    "active_learning_indices": "interop",
    "apply_calibrator": "interop",
    "attach_explanations": "interop",
    "drift_verdict": "interop",
    "from_conformal_pvalues": "interop",
    "from_prediction_sets": "interop",
    "modal_query_strategy": "interop",
    "from_rejection_mask": "interop",
    "from_prediction_intervals": "interop",
    "from_evaluation_scores": "interop",
    # cascade.py
    "CASCADE_CAVEAT": "cascade", "CascadeCase": "cascade",
    "CascadeDecision": "cascade", "CascadeGate": "cascade",
    "evaluate_cascade": "cascade",
    "from_deferral_scores": "cascade",
    # regression.py
    "REGRESSION_CAVEAT": "regression",
    "REGRESSION_SIGNALS": "regression",
    "RegressionCase": "regression",
    "RegressionDecision": "regression",
    "RegressionGate": "regression",
    "REGRESSION_MIN_SPEARMAN": "regression",
    "evaluate_regression": "regression",
    # pacing.py
    "PACING_CAVEAT": "pacing", "PACING_STRATEGIES": "pacing",
    "PacingCase": "pacing", "evaluate_pacing": "pacing",
    "pacing_plan": "pacing",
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
    # teams.py
    "TEAMS_CAVEAT": "teams",
    "QueuePolicy": "teams",
    "ask_rate_report": "teams",
    "candidate_log_rows": "teams",
    "evaluate_inspection": "teams",
    "from_candidate_log": "teams",
    "from_detection_log": "teams",
    "from_pred_sigma": "teams",
    "inspection_band": "teams",
    "inspection_decisions": "teams",
    "intervention_budget": "teams",
    "materials_decisions": "teams",
    "sigma_validity_check": "teams",
    "threshold_semantics_table": "teams",
    "translate_threshold": "teams",
    "write_candidate_log": "teams",
    # spine.py -- one case / decision / queue underneath the doors
    "DECISION_ACTIONS": "spine", "Case": "spine",
    "EarnedBar": "spine", "as_decision": "spine",
    "best_threshold": "spine", "calibration_race": "spine",
    "case_from_row": "spine", "cases_from_adapter_result": "spine",
    "cases_from_candidate_log": "spine",
    "cases_from_rows": "spine", "cases_to_arrays": "spine",
    "earned_verdict": "spine", "gate_from_dict": "spine",
    "gate_from_json": "spine", "gate_to_dict": "spine",
    "gate_to_json": "spine", "priced_queue": "spine",
    "threshold_sweep": "spine",
    # outer.py -- before/after the decision moment
    "OUTER_CAVEAT": "outer",
    "Expert": "outer",
    "LiveMonitor": "outer",
    "assign_experts": "outer",
    "congestion_price": "outer",
    "congestion_priced_queue": "outer",
    "correct_later_decision": "outer",
    "design_ask": "outer",
    "estimate_expert_reliability": "outer",
    "evaluate_correct_later": "outer",
    "route_to_expert": "outer",
}

_SUBMODULES = frozenset(_LAZY.values()) | {"cli"}


def __getattr__(name):
    submodule = _LAZY.get(name)
    if submodule is not None:
        value = getattr(_import_module("." + submodule, __name__), name)
        globals()[name] = value  # cache: next access is direct
        return value
    if name in _SUBMODULES:
        return _import_module("." + name, __name__)
    raise AttributeError(
        "module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)


__all__ = [
    "ACTION_CAVEAT", "ACTION_TIERS", "ACTIONS", "ActionCase",
    "ActionDecision", "ActionGate", "evaluate_action", "from_action_logs",
    "calibration_report", "SCREENING_CAVEAT", "ScreenCandidate",
    "compare_ask_vs_test", "GROUP_CAVEAT", "evaluate_group_gate",
    "fit_group_thresholds", "REFERRAL_CAVEAT", "ScreeningGate",
    "evaluate_screening", "select_batch", "value_of_test",
    "ScreeningSession", "batch_evsi", "marginal_value_of_test",
    "sequential_screen", "should_stop", "candidates_from_posterior",
    "candidates_from_botorch_posterior", "candidates_from_covariance",
    "candidates_from_skopt_gp", "candidates_from_ax_predictions",
    "compare_acquisition_to_voi", "REQUIREMENTS_CAVEAT", "RequirementCase",
    "RequirementGate", "TradespaceCandidate", "requirement_clarification",
    "select_tradespace", "standards_mapping", "vagueness_scan",
    "apply_platt", "binomial_lower_bound", "fit_platt",
    "min_positives_to_certify", "FUSION_METHODS", "FusionResult",
    "apply_disagreement", "disagreement_report", "fuse_sources",
    "EarnedPenalty", "earned_penalty", "disagreement_triage",
    "ReliabilityWeights", "reliability_weights", "age_report",
    "age_weighted_cases", "decay_weight", "markdown_age_report",
    "stale_triage", "drift_diagnosis", "recalibration_plan",
    "age_gradient_test", "gated_age_weighted_cases", "period_shift_alarm",
    "ANOMALY_CAVEAT", "ANOMALY_KINDS", "anomaly_flags",
    "markdown_anomaly_report", "triage_anomalies", "SMALL_CANDIDATE_MAX",
    "SMALL_CANDIDATE_POLICIES", "calibrate_anomaly_thresholds",
    "SET_LOSSES", "SET_SIGNALS", "SetCase", "SetDecision", "SetGate",
    "evaluate_setvalued", "from_ranked_sets", "set_is_wrong",
    "set_signals", "triage_setvalued", "PERTURBATION_KINDS",
    "STRENGTH_LADDER", "calibrate_perturbation", "make_perturbation",
    "markdown_perturbation_report", "perturbation_levels", "text_signals",
    "rank_by_text_uncertainty", "net_delta_l", "from_agreement",
    "agreement_signal", "SampleResult", "BlackBoxSampler", "KNOWN_WRONG",
    "AdapterResult", "Decision", "Episode", "SequentialGate", "ShadowGate",
    "export_review_queue", "flag_cases", "quick_report", "review_queue",
    "triage", "uncertainty_curve", "wrap_predict", "Step",
    "INTEROP_CAVEAT", "PredictionSetResult",
    "active_learning_indices", "apply_calibrator",
    "attach_explanations", "drift_verdict",
    "from_conformal_pvalues", "from_prediction_sets",
    "modal_query_strategy", "from_rejection_mask", "from_prediction_intervals", "from_evaluation_scores",
    "EscalationGate", "Gate", "apply_temperature", "auroc", "build_report",
    "cost_worksheet", "check_scores", "clarification_question",
    "compare_policies_simulated", "compare_signals", "evaluate_sequential",
    "DAMAGE_PREREQUISITE",
    "confidence", "evaluate", "fit_temperature", "from_dataframe",
    "from_jsonl", "from_predict_proba", "from_topk", "grouped_split",
    "group_report", "latent_to_episodes", "make_episode",
    "make_latent_episodes", "markdown_report", "n_for_selective_risk",
    "n_for_wrong_commit_reduction", "rank_label_next",
    "read_logged_scores", "risk_coverage", "shift_check",
    "score_discrimination_check", "DISCRIMINATION_MIN_AUROC",
    "simulate_policy", "signals", "write_logged_scores",
    "to_probabilities",
    "CASCADE_CAVEAT", "CascadeCase", "CascadeDecision", "CascadeGate",
    "evaluate_cascade", "from_deferral_scores",
    "REGRESSION_CAVEAT", "REGRESSION_SIGNALS", "RegressionCase",
    "RegressionDecision", "RegressionGate", "evaluate_regression",
    "REGRESSION_MIN_SPEARMAN",
    "PACING_CAVEAT", "PACING_STRATEGIES", "PacingCase",
    "evaluate_pacing", "pacing_plan",
    "ASSURANCE_CAVEAT", "apply_recalibrator", "aurc_report",
    "break_even_prices", "certified_threshold", "crc_threshold",
    "recalibrate", "sensitivity_curves",
    "AUDIT_CAVEAT", "assurance_sample", "audit_scalar_log",
    "expected_loss_queue", "from_scalar_log",
    "markdown_audit_report", "threshold_decision_record",
    "track_overturns", "from_label_scores", "from_proba",
    "TEAMS_CAVEAT", "QueuePolicy", "ask_rate_report", "candidate_log_rows", "evaluate_inspection", "from_candidate_log", "from_detection_log", "from_pred_sigma", "inspection_band", "inspection_decisions", "intervention_budget", "materials_decisions", "sigma_validity_check", "threshold_semantics_table", "translate_threshold", "write_candidate_log",
    "OUTER_CAVEAT", "Expert", "LiveMonitor", "assign_experts",
    "congestion_price", "congestion_priced_queue",
    "correct_later_decision", "design_ask",
    "estimate_expert_reliability", "evaluate_correct_later",
    "route_to_expert",
    "Case", "DECISION_ACTIONS", "EarnedBar", "as_decision",
    "best_threshold", "calibration_race", "case_from_row",
    "cases_from_adapter_result", "cases_from_candidate_log",
    "cases_from_rows", "cases_to_arrays", "earned_verdict",
    "gate_from_dict", "gate_from_json", "gate_to_dict",
    "gate_to_json", "priced_queue", "threshold_sweep",
]

# For type checkers and editors only; never imported at runtime,
# so the lazy loading above is unaffected.
if TYPE_CHECKING:
    from .adapters import (
        cost_worksheet, from_dataframe, from_jsonl, from_predict_proba,
        from_topk, grouped_split, rank_label_next,
        from_label_scores, from_proba,
    )
    from .audit import (
        AUDIT_CAVEAT, assurance_sample, audit_scalar_log,
        expected_loss_queue, from_scalar_log,
        markdown_audit_report, threshold_decision_record,
        track_overturns,
    )
    from .gate import (
        KNOWN_WRONG, AdapterResult, apply_temperature, fit_temperature,
        write_logged_scores, Decision, EscalationGate, Gate, auroc,
        check_scores, clarification_question, confidence, evaluate,
        group_report, n_for_selective_risk, n_for_wrong_commit_reduction,
        read_logged_scores, risk_coverage, shift_check, signals,
        to_probabilities, score_discrimination_check,
        DISCRIMINATION_MIN_AUROC,
    )
    from .compare import (
        compare_signals,
    )
    from .report import (
        build_report, markdown_report,
    )
    from .sequential import (
        Episode, SequentialGate, Step, compare_policies_simulated,
        evaluate_sequential, latent_to_episodes, make_episode,
        make_latent_episodes, simulate_policy,
    )
    from .outer import (
        OUTER_CAVEAT, Expert, LiveMonitor, assign_experts,
        congestion_price, congestion_priced_queue,
        correct_later_decision, design_ask,
        estimate_expert_reliability, evaluate_correct_later,
        route_to_expert,
    )
    from .shadow import (
        ShadowGate,
    )
    from .scorefree import (
        BlackBoxSampler, SampleResult, agreement_signal, from_agreement,
        net_delta_l, rank_by_text_uncertainty, text_signals,
    )
    from .perturb import (
        PERTURBATION_KINDS, STRENGTH_LADDER, calibrate_perturbation,
        make_perturbation, markdown_perturbation_report,
        perturbation_levels,
    )
    from .setvalued import (
        SET_LOSSES, SET_SIGNALS, SetCase, SetDecision, SetGate,
        evaluate_setvalued, from_ranked_sets, set_is_wrong, set_signals,
        triage_setvalued,
    )
    from .multisource import (
        FUSION_METHODS, EarnedPenalty, FusionResult, ReliabilityWeights,
        apply_disagreement, disagreement_report, disagreement_triage,
        earned_penalty, fuse_sources, reliability_weights,
    )
    from .staleness import (
        age_gradient_test, age_report, age_weighted_cases, decay_weight,
        drift_diagnosis, gated_age_weighted_cases, markdown_age_report,
        period_shift_alarm, recalibration_plan, stale_triage,
    )
    from .anomaly import (
        ANOMALY_CAVEAT, ANOMALY_KINDS, SMALL_CANDIDATE_MAX,
        SMALL_CANDIDATE_POLICIES, anomaly_flags,
        calibrate_anomaly_thresholds, markdown_anomaly_report,
        triage_anomalies,
    )
    from .action import (
        ACTION_CAVEAT, ACTION_TIERS, ACTIONS, ActionCase, ActionDecision,
        ActionGate, calibration_report, evaluate_action, from_action_logs,
    )
    from .screening import (
        SCREENING_CAVEAT, ScreenCandidate, ScreeningSession, batch_evsi,
        candidates_from_ax_predictions, candidates_from_botorch_posterior,
        candidates_from_covariance, candidates_from_posterior,
        candidates_from_skopt_gp, compare_acquisition_to_voi,
        compare_ask_vs_test, evaluate_screening, marginal_value_of_test,
        select_batch, sequential_screen, should_stop, value_of_test,
    )
    from .requirements import (
        REQUIREMENTS_CAVEAT, RequirementCase, RequirementGate,
        TradespaceCandidate, requirement_clarification, select_tradespace,
        standards_mapping, vagueness_scan,
    )
    from .groups import (
        GROUP_CAVEAT, evaluate_group_gate, fit_group_thresholds,
    )
    from .referral import (
        REFERRAL_CAVEAT, ScreeningGate, apply_platt, binomial_lower_bound,
        fit_platt, min_positives_to_certify,
    )
    from .partial import (
        export_review_queue, flag_cases, quick_report, review_queue,
        triage, uncertainty_curve, wrap_predict,
    )
    from .interop import (
        INTEROP_CAVEAT, PredictionSetResult,
        active_learning_indices, apply_calibrator,
        attach_explanations, drift_verdict,
        from_conformal_pvalues, from_evaluation_scores,
        from_prediction_intervals, from_prediction_sets,
        from_rejection_mask, modal_query_strategy,
    )
    from .teams import (
        TEAMS_CAVEAT, QueuePolicy, ask_rate_report,
        candidate_log_rows, evaluate_inspection, from_candidate_log,
        from_detection_log, from_pred_sigma, inspection_band,
        inspection_decisions, intervention_budget,
        materials_decisions, sigma_validity_check,
        threshold_semantics_table, translate_threshold,
        write_candidate_log,
    )
    from .assurance import (
        ASSURANCE_CAVEAT, apply_recalibrator, aurc_report,
        break_even_prices, certified_threshold, crc_threshold,
        recalibrate, sensitivity_curves,
    )

    from .spine import (
        DECISION_ACTIONS, Case, EarnedBar, as_decision,
        best_threshold, calibration_race, case_from_row,
        cases_from_adapter_result, cases_from_candidate_log,
        cases_from_rows, cases_to_arrays, earned_verdict,
        gate_from_dict, gate_from_json, gate_to_dict,
        gate_to_json, priced_queue, threshold_sweep,
    )
