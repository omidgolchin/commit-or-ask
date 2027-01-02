"""Experiments built on commit-or-ask: the same commit-or-ask idea in
other shapes (multi-step agents, sets, robot actions, screening, ...).

Nothing here is a stable promise. A module moves into the main package
when it has helped on real data that someone other than the author
supplied; it is removed when it has not earned its place.
"""

from importlib import import_module as _import_module

__version__ = "0.1.0"

# name -> submodule that defines it
_LAZY = {
    # sequential.py
    "DAMAGE_PREREQUISITE": "sequential",
    "Episode": "sequential",
    "SequentialGate": "sequential",
    "Step": "sequential",
    "compare_policies_simulated": "sequential",
    "evaluate_sequential": "sequential",
    "latent_to_episodes": "sequential",
    "make_episode": "sequential",
    "make_latent_episodes": "sequential",
    "simulate_policy": "sequential",
    # scorefree.py
    "BlackBoxSampler": "scorefree",
    "SampleResult": "scorefree",
    "agreement_signal": "scorefree",
    "from_agreement": "scorefree",
    "net_delta_l": "scorefree",
    "rank_by_text_uncertainty": "scorefree",
    "text_signals": "scorefree",
    # perturb.py
    "PERTURBATION_KINDS": "perturb",
    "STRENGTH_LADDER": "perturb",
    "calibrate_perturbation": "perturb",
    "make_perturbation": "perturb",
    "markdown_perturbation_report": "perturb",
    "perturbation_levels": "perturb",
    # compare.py
    "chart_comparison": "compare",
    "compare_rules": "compare",
    "latex_comparison": "compare",
    "markdown_comparison": "compare",
    "read_decision_log": "compare",
    "write_comparison": "compare",
    # repeats.py
    "REPEATS_CAVEAT": "repeats",
    "score_from_repeats": "repeats",
    "score_log_from_repeats": "repeats",
    # recheck.py
    "recheck_cutoff": "recheck",
    # missing.py
    "MISSING_CAVEAT": "missing",
    "MissingInfoGate": "missing",
    "missing_fields": "missing",
    # setvalued.py
    "SET_LOSSES": "setvalued",
    "SET_SIGNALS": "setvalued",
    "SetCase": "setvalued",
    "SetDecision": "setvalued",
    "SetGate": "setvalued",
    "evaluate_setvalued": "setvalued",
    "from_ranked_sets": "setvalued",
    "set_is_wrong": "setvalued",
    "set_signals": "setvalued",
    "triage_setvalued": "setvalued",
    # multisource.py
    "EarnedPenalty": "multisource",
    "FUSION_METHODS": "multisource",
    "FusionResult": "multisource",
    "ReliabilityWeights": "multisource",
    "apply_disagreement": "multisource",
    "disagreement_report": "multisource",
    "disagreement_triage": "multisource",
    "earned_penalty": "multisource",
    "fuse_sources": "multisource",
    "reliability_weights": "multisource",
    # staleness.py
    "age_gradient_test": "staleness",
    "age_report": "staleness",
    "decay_weight": "staleness",
    "drift_diagnosis": "staleness",
    "markdown_age_report": "staleness",
    "period_shift_alarm": "staleness",
    "recalibration_plan": "staleness",
    "stale_triage": "staleness",
    # anomaly.py
    "ANOMALY_CAVEAT": "anomaly",
    "ANOMALY_KINDS": "anomaly",
    "SMALL_CANDIDATE_MAX": "anomaly",
    "SMALL_CANDIDATE_POLICIES": "anomaly",
    "anomaly_flags": "anomaly",
    "calibrate_anomaly_thresholds": "anomaly",
    "markdown_anomaly_report": "anomaly",
    "triage_anomalies": "anomaly",
    # action.py
    "ACTIONS": "action",
    "ACTION_CAVEAT": "action",
    "ACTION_TIERS": "action",
    "ActionCase": "action",
    "ActionDecision": "action",
    "ActionGate": "action",
    "calibration_report": "action",
    "evaluate_action": "action",
    "from_action_logs": "action",
    # screening.py
    "SCREENING_CAVEAT": "screening",
    "ScreenCandidate": "screening",
    "ScreeningSession": "screening",
    "batch_evsi": "screening",
    "candidates_from_ax_predictions": "screening",
    "candidates_from_botorch_posterior": "screening",
    "candidates_from_covariance": "screening",
    "candidates_from_posterior": "screening",
    "candidates_from_skopt_gp": "screening",
    "compare_acquisition_to_voi": "screening",
    "compare_ask_vs_test": "screening",
    "evaluate_screening": "screening",
    "marginal_value_of_test": "screening",
    "select_batch": "screening",
    "sequential_screen": "screening",
    "should_stop": "screening",
    "value_of_test": "screening",
    # requirements.py
    "REQUIREMENTS_CAVEAT": "requirements",
    "RequirementCase": "requirements",
    "RequirementGate": "requirements",
    "TradespaceCandidate": "requirements",
    "requirement_clarification": "requirements",
    "select_tradespace": "requirements",
    "standards_mapping": "requirements",
    "vagueness_scan": "requirements",
    # groups.py
    "GROUP_CAVEAT": "groups",
    "evaluate_group_gate": "groups",
    "fit_group_thresholds": "groups",
    # referral.py
    "REFERRAL_CAVEAT": "referral",
    "ScreeningGate": "referral",
    "apply_platt": "referral",
    "binomial_lower_bound": "referral",
    "fit_platt": "referral",
    "min_positives_to_certify": "referral",
    # interop.py
    "INTEROP_CAVEAT": "interop",
    "PredictionSetResult": "interop",
    "active_learning_indices": "interop",
    "apply_calibrator": "interop",
    "attach_explanations": "interop",
    "drift_verdict": "interop",
    "from_conformal_pvalues": "interop",
    "from_evaluation_scores": "interop",
    "from_prediction_intervals": "interop",
    "from_prediction_sets": "interop",
    "from_rejection_mask": "interop",
    "modal_query_strategy": "interop",
    # cascade.py
    "CASCADE_CAVEAT": "cascade",
    "CascadeCase": "cascade",
    "CascadeDecision": "cascade",
    "CascadeGate": "cascade",
    "evaluate_cascade": "cascade",
    "from_deferral_scores": "cascade",
    # regression.py
    "REGRESSION_CAVEAT": "regression",
    "REGRESSION_MIN_SPEARMAN": "regression",
    "REGRESSION_SIGNALS": "regression",
    "RegressionCase": "regression",
    "RegressionDecision": "regression",
    "RegressionGate": "regression",
    "evaluate_regression": "regression",
    # pacing.py
    "PACING_CAVEAT": "pacing",
    "PACING_STRATEGIES": "pacing",
    "PacingCase": "pacing",
    "evaluate_pacing": "pacing",
    "pacing_plan": "pacing",
    # teams.py
    "QueuePolicy": "teams",
    "TEAMS_CAVEAT": "teams",
    "ask_rate_report": "teams",
    "candidate_log_rows": "teams",
    "cases_from_candidate_log": "teams",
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
    # outer.py
    "Expert": "outer",
    "LiveMonitor": "outer",
    "OUTER_CAVEAT": "outer",
    "assign_experts": "outer",
    "congestion_price": "outer",
    "congestion_priced_queue": "outer",
    "correct_later_decision": "outer",
    "design_ask": "outer",
    "estimate_expert_reliability": "outer",
    "evaluate_correct_later": "outer",
    "route_to_expert": "outer",
}

_SUBMODULES = frozenset(_LAZY.values())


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


__all__ = sorted(_LAZY)
