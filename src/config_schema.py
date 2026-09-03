"""Dependency-free semantic checks for FairU-GSL configuration keys.

The training CLI exposes a few convenience defaults globally even though the
corresponding values are consumed by only some backbones.  This module keeps
checked-in configs, tuning grids, and saved result configs from treating those
inactive values as scientific hyperparameters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from numbers import Real
import re


RUNNABLE_BACKBONES = frozenset({"GRCN", "PROGNN", "PROSE", "IDGL", "SLAPS", "SUBLIME"})
FORBIDDEN_FIXED_PARAMETER_KEYS = frozenset({
    "config",
    "device",
    "evaluate_test",
    "model_selection",
    "n_runs",
    "results_dir",
    "run_name",
    "checkpoint_dir",
    "tuning_provenance",
})

# These controls define the paper's two-stage execution contract.  They are
# protocol values, not validation-search dimensions; callers should pin them
# in a manifest/base config and record any explicit stage-1 budget assumption.
PAPER_STAGE_KEYS = frozenset({
    "paper_strict",
    "freeze_backbone",
    "backbone_pretrain_epochs",
    "paper_variant",
})

# Keys listed here are meaningful only for the named backbone. Shared data,
# optimization, entropy, and FairU-GSL keys are intentionally absent.  In
# particular, ``tau`` is the paper's global FairU gate scale; PROSE's separate
# bootstrap interpolation is named ``bootstrap_tau``.
BACKBONE_CONFIG_KEYS = {
    "GRCN": frozenset({
        "fusion_ratio",
        "k",
        "skip_graph_learning",
        "use_phi",
        "use_sparse",
    }),
    "PROGNN": frozenset({
        "delta_eps_init",
        "fair_mode",
        "prognn_alpha",
        "prognn_beta",
        "prognn_gamma",
        "prognn_lambda",
        "prognn_symmetric",
        "use_sparse",
    }),
    "PROSE": frozenset({
        "anchor_adj_fusion_ratio",
        "anchor_num",
        "anchor_weight",
        "bn_cls",
        "bootstrap_interval",
        "contrast_batch_size",
        "delta_eps_init",
        "dropedge_rate",
        "dropout_cls",
        "emb_fusion_ratio",
        "epsilon",
        "fair_mode",
        "head_num",
        "head_tail_mi",
        "hidden_dim",
        "hidden_dim_cls",
        "lr_cl",
        "maskfeat_rate_anchor",
        "maskfeat_rate_learner",
        "mi_ratio",
        "nlayers",
        "nlayers_cls",
        "proj_dim",
        "rep_dim",
        "stage_ks",
        "bootstrap_tau",
        "w_decay_cl",
    }),
    "IDGL": frozenset({
        "debias_hidden_alpha",
        "degree_ratio",
        "delta_eps_init",
        "eps_adj",
        "fair_mode",
        "feat_adj_dropout",
        "graph_fair_weight",
        "graph_learn_epsilon",
        "graph_learn_epsilon2",
        "graph_learn_num_pers",
        "graph_learn_topk",
        "graph_learn_topk2",
        "graph_skip_conn",
        "max_iter",
        "num_anchors",
        "scalable_run",
        "smoothness_ratio",
        "sparsity_ratio",
        "update_adj_ratio",
    }),
    "SLAPS": frozenset({
        "dae_hidden",
        "dae_mask_ratio",
        "dae_weight",
        "delta_eps_init",
        "fair_mode",
        "fusion_ratio",
        "hidden_adj",
        "k",
        "non_linearity",
        "use_sparse_fair",
    }),
    "SUBLIME": frozenset({
        "k",
        "sublime_max_dense",
        "type_learner",
        "hidden_dim",
        "use_phi",
    }),
}

# Some names also occur in one adapter's historical configuration namespace,
# but they affect the shared FairU refinement in every adapter.  Treating them
# as backbone-local would make a valid GRCN/IDGL/etc. paper config fail the
# inactive-key check (and would drop the value from its scientific hash).
SHARED_FAIRU_CONFIG_KEYS = frozenset({
    "tau",
    "fairu_tau",       # legacy alias used by older PROSE configs
    "use_phi",
})

FAIR_MODES = {
    "PROGNN": frozenset({"default", "D", "E", "F"}),
    "PROSE": frozenset({"default", "D", "E", "F"}),
    # IDGL's F branch currently evaluates a different output from the cached
    # detached fairness path, so strict configs block it until that contract is
    # reconciled and rerun.
    "IDGL": frozenset({"default", "D", "E", "G"}),
    "SLAPS": frozenset({"default", "E"}),
    "SUBLIME": frozenset({"default", "paper"}),
}

# These branches remain in train.py for legacy compatibility, but the current
# runner fixes use_diffusion=False, so explicitly configuring them has no effect.
DEAD_CONFIG_KEYS = frozenset({"cl_lr", "cl_weight", "diff_lr"})

ALL_BACKBONE_CONFIG_KEYS = frozenset().union(*BACKBONE_CONFIG_KEYS.values())
MODE_E_INACTIVE_KEYS = frozenset({"delta_eps", "lambda_init"})
MODE_G_INACTIVE_KEYS = frozenset({
    "beta",
    "delta_eps",
    "delta_eps_init",
    "fair_lr",
    "init_value",
    "lambda_init",
    "ungsl_lr",
    "use_fairdrop",
})
AUXILIARY_HIDDEN_WEIGHTS = ("adv_weight", "fair_cl_weight")

# Values fixed by the main FairU-GSL method.  They are checked only for the
# explicit paper-strict protocol; documented ablations may still use the
# legacy/non-strict path with their own values.
PAPER_FIXED_VALUES = {
    "tau": 2.0,
    "beta": 0.1,
    "delta_eps": 0.2,
}

# The uncertainty vector U is the mean entropy of exactly three independent
# GCN probes in the manuscript.  Keep the value centralized for every strict
# preflight path (train.py, tuning, and release validation).
PAPER_ENTROPY_RUNS = 3

# ``paper_strict`` controls the staged execution boundary (backbone first,
# FairU refinement second).  A separate variant identifier is required for any
# strict run that intentionally changes a main-method component.  Keeping the
# identifiers here, instead of inferring a method from a few booleans, makes a
# result self-describing and prevents an UnGSL control or ablation from being
# uploaded as the main FairU-GSL result.
PAPER_VARIANT_IDS = frozenset({
    "main",
    "ungsl_control",
    "ablation_wo_phi",
    "ablation_wo_sfs",
    "ablation_wo_offset",
    "ablation_wo_lfair",
    "ablation_lfair_only",
    "ablation_per_group_epsilon",
    "ablation_full",
    "ablation_offset_sensitivity",
})
PAPER_VARIANT_ALIASES = {
    "fairu": "main",
    "fairu_gsl": "main",
    "fairu-gsl": "main",
    # Table 5's ``Full`` row is the main method, not a separate ablation.
    "full": "main",
    "ungsl": "ungsl_control",
    "un_gsl": "ungsl_control",
    "un-gsl": "ungsl_control",
    "baseline": "ungsl_control",
    "control": "ungsl_control",
    "w_o_phi": "ablation_wo_phi",
    "wo_phi": "ablation_wo_phi",
    "w/o_phi": "ablation_wo_phi",
    "w_o_sfs": "ablation_wo_sfs",
    "wo_sfs": "ablation_wo_sfs",
    "w_o_offset": "ablation_wo_offset",
    "wo_offset": "ablation_wo_offset",
    "w_o_lfair": "ablation_wo_lfair",
    "wo_lfair": "ablation_wo_lfair",
    "lfair_only": "ablation_lfair_only",
    "per_group_epsilon": "ablation_per_group_epsilon",
    "per-group_epsilon": "ablation_per_group_epsilon",
    "offset_sensitivity": "ablation_offset_sensitivity",
}
_CUSTOM_ABLATION_RE = re.compile(r"^ablation_[a-z0-9][a-z0-9_-]*$")


def normalized_paper_variant(value: object) -> str | None:
    """Return a canonical protocol variant, or ``None`` when unspecified.

    Known Table 5 labels have stable machine-readable IDs.  Additional
    explicitly named ablations are accepted only with an ``ablation_`` prefix;
    they can never be interpreted as the main method.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("paper_variant must be a string")
    raw = value.strip().lower()
    if not raw:
        return None
    raw = raw.replace(" ", "_")
    canonical = PAPER_VARIANT_ALIASES.get(raw, raw)
    if canonical in PAPER_VARIANT_IDS or _CUSTOM_ABLATION_RE.fullmatch(canonical):
        return canonical
    raise ValueError(
        "unknown paper_variant {!r}; use 'main', 'ungsl_control', or an "
        "explicit ablation_* identifier".format(value)
    )


def paper_variant_kind(value: object) -> str:
    """Classify a canonical variant for result/provenance metadata."""
    variant = normalized_paper_variant(value)
    if variant is None:
        return "unspecified"
    if variant == "main":
        return "main"
    if variant == "ungsl_control":
        return "control"
    return "ablation"


def _effective_sfs(values: Mapping[str, object]) -> object:
    """Resolve the current SFS spelling and its backwards-compatible alias."""
    # argparse uses ``None`` as the default for the new spelling so an
    # explicitly supplied legacy ``use_fairdrop`` value can remain effective.
    if "use_sfs" in values and values["use_sfs"] is not None:
        return values["use_sfs"]
    return values.get("use_fairdrop", True)


def _strict_component_overrides(values: Mapping[str, object]) -> bool:
    """Whether explicitly supplied values depart from the main protocol."""
    expected = {
        "tau": 2.0,
        "beta": 0.1,
        "delta_eps": 0.2,
        "use_phi": True,
        "fair_mode": "default",
        "class_weight_strength": 0.0,
    }
    for key, target in expected.items():
        if key not in values:
            continue
        value = values[key]
        # ``bool`` is a subclass of ``numbers.Real`` in Python, but the
        # boolean FairU switches must be compared by identity/value rather
        # than treated as numeric hyperparameters.
        if isinstance(target, Real) and not isinstance(target, bool):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or abs(float(value) - float(target)) > 1e-12
            ):
                return True
        elif value != target:
            return True
    sfs = _effective_sfs(values)
    if sfs is not True:
        return True
    return False


def normalized_backbone(value: object) -> str:
    """Return the canonical uppercase backbone name."""
    return str(value or "GRCN").upper()


def auxiliary_hidden_errors(
    backbone: object,
    values: Mapping[str, object],
    *,
    n_nodes: int | None = None,
) -> list[str]:
    """Reject auxiliary losses when a branch has no uniform hidden output.

    IDGL chooses its scalable classifier from the dataset size when
    ``scalable_run`` is omitted, so callers may supply ``n_nodes`` after data
    loading to resolve that otherwise-dynamic branch before model creation.
    """
    name = normalized_backbone(backbone)
    errors: list[str] = []
    active: list[str] = []

    for key in AUXILIARY_HIDDEN_WEIGHTS:
        if key not in values:
            continue
        raw_weight = values[key]
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, Real):
            errors.append(f"{key} must be a JSON number")
        elif raw_weight > 0:
            active.append(key)

    if name == "PROSE" and active:
        errors.append(
            "PROSE does not expose the uniform classifier hidden representation "
            "required by: " + ", ".join(active)
        )

    if name == "IDGL":
        if "scalable_run" in values:
            raw_scalable = values["scalable_run"]
            if not isinstance(raw_scalable, bool):
                errors.append("IDGL scalable_run must be a JSON boolean")
                scalable_run = False
            else:
                scalable_run = raw_scalable
        else:
            scalable_run = n_nodes is not None and n_nodes > 3000

        if scalable_run and active:
            errors.append(
                "IDGL scalable execution does not expose the uniform classifier "
                "hidden representation required by: " + ", ".join(active)
            )

    return errors


def semantic_config_errors(
    backbone: object,
    values: Mapping[str, object],
    explicit_keys: Iterable[str] | None = None,
    *,
    n_nodes: int | None = None,
) -> list[str]:
    """Report explicit keys or mode combinations that cannot affect a run."""
    name = normalized_backbone(backbone)
    if name not in RUNNABLE_BACKBONES:
        return [f"unsupported backbone {name!r}"]

    keys = set(values if explicit_keys is None else explicit_keys)
    allowed = BACKBONE_CONFIG_KEYS[name]
    errors: list[str] = []

    # Fail before a GPU run for structural parameters whose invalid values
    # otherwise surface as opaque ``topk``/range errors deep in an adapter.
    # ``None`` remains valid for optional IDGL sparsifiers.
    def require_positive_int(key: str) -> None:
        if key not in values or values.get(key) is None:
            return
        raw = values.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            errors.append(f"{key} must be a positive integer")

    for key in ("k", "anchor_num", "num_anchors", "max_iter",
                "sublime_max_dense", "graph_learn_num_pers"):
        require_positive_int(key)
    for key in ("graph_learn_topk", "graph_learn_topk2"):
        require_positive_int(key)

    stage_ks = values.get("stage_ks")
    if stage_ks is not None:
        if not isinstance(stage_ks, list):
            errors.append("stage_ks must be a list of fractions")
        else:
            for index, fraction in enumerate(stage_ks):
                if (
                    isinstance(fraction, bool)
                    or not isinstance(fraction, Real)
                    or not math.isfinite(float(fraction))
                    or not 0.0 < float(fraction) <= 1.0
                ):
                    errors.append(
                        f"stage_ks[{index}] must be a finite fraction in (0, 1]"
                    )

    def require_unit_interval(key: str) -> None:
        if key not in values or values.get(key) is None:
            return
        raw = values.get(key)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, Real)
            or not math.isfinite(float(raw))
            or not 0.0 <= float(raw) <= 1.0
        ):
            errors.append(f"{key} must be a finite number in [0, 1]")

    for key in (
        "fusion_ratio", "emb_fusion_ratio", "anchor_adj_fusion_ratio",
        "graph_skip_conn", "update_adj_ratio", "dropedge_rate",
        "dae_mask_ratio",
    ):
        require_unit_interval(key)

    wrong_backbone = sorted(
        key for key in keys
        if key in ALL_BACKBONE_CONFIG_KEYS
        and key not in SHARED_FAIRU_CONFIG_KEYS
        and key not in allowed
    )
    if wrong_backbone:
        errors.append(
            f"configuration key(s) are inactive for {name}: "
            + ", ".join(wrong_backbone)
        )

    dead = sorted(keys & DEAD_CONFIG_KEYS)
    if dead:
        errors.append(
            "configuration key(s) target disabled diffusion branches: "
            + ", ".join(dead)
        )

    errors.extend(auxiliary_hidden_errors(name, values, n_nodes=n_nodes))

    # Validate the protocol marker before checking variant-specific overrides.
    # A missing marker is tolerated only for an otherwise unmodified strict
    # main config (legacy callers used to omit it); any intentional departure
    # must carry an explicit non-main marker.
    raw_variant = values.get("paper_variant")
    try:
        variant = normalized_paper_variant(raw_variant)
    except ValueError as error:
        errors.append(str(error))
        variant = None
    raw_strict = values.get("paper_strict", False)
    if "paper_strict" in keys and not isinstance(raw_strict, bool):
        errors.append("paper_strict must be a JSON boolean")
    strict = raw_strict is True
    if raw_variant is not None and not isinstance(raw_variant, str):
        # ``normalized_paper_variant`` already reports this, but keep the
        # branch explicit for callers that pass a non-JSON mapping value.
        if not any("paper_variant must be a string" in item for item in errors):
            errors.append("paper_variant must be a string")
    if strict and variant is None and _strict_component_overrides(values):
        errors.append(
            "paper_strict config changes a main-method component; set an explicit "
            "paper_variant such as 'ungsl_control' or 'ablation_wo_phi'"
        )
    if not strict and variant == "main":
        errors.append(
            "paper_variant='main' requires paper_strict=true; label legacy runs "
            "as an explicit ablation/control instead"
        )

    # ``use_sfs`` is the paper spelling; ``use_fairdrop`` is retained as a
    # compatibility alias.  Never allow both to silently disagree.
    if "use_sfs" in keys and "use_fairdrop" in keys:
        if bool(values["use_sfs"]) != bool(values["use_fairdrop"]):
            errors.append("use_sfs and use_fairdrop must have the same value")

    for key in ("use_sfs", "use_fairdrop", "use_phi"):
        # ``use_sfs=None`` is the parser sentinel, not a persisted setting.
        # Reject null only when it was explicitly supplied in a config/CLI.
        if key in values and (key in keys or values[key] is not None) \
                and not isinstance(values[key], bool):
            errors.append(f"{key} must be a JSON boolean")

    for key in ("tau", "fairu_tau"):
        if key not in values:
            continue
        raw_tau = values[key]
        if isinstance(raw_tau, bool) or not isinstance(raw_tau, Real):
            errors.append(f"{key} must be a JSON number")
        elif abs(float(raw_tau) - 2.0) > 1e-12:
            errors.append(f"{key} is fixed at 2.0 by the paper FairU gate")
    if "tau" in values and "fairu_tau" in values:
        tau_value = values["tau"]
        alias_value = values["fairu_tau"]
        if (
            isinstance(tau_value, Real)
            and not isinstance(tau_value, bool)
            and isinstance(alias_value, Real)
            and not isinstance(alias_value, bool)
            and abs(float(tau_value) - float(alias_value)) > 1e-12
        ):
            errors.append("tau and fairu_tau must have the same value")

    # ``train.py`` deliberately fails closed for a paper-strict run.  Keep the
    # same check in the dependency-free schema so materialized configs and
    # validation candidates cannot pass preflight only to fail at launch.
    if strict:
        if values.get("model_selection", "paper") != "paper":
            errors.append(
                "paper-strict runs must use model_selection='paper' "
                "(validation score 1-ACC+DeltaSP+DeltaEO)"
            )
        if values.get("freeze_backbone") is not True:
            errors.append("paper_strict=true requires freeze_backbone=true")
        pretrain_epochs = values.get("backbone_pretrain_epochs")
        if (
            isinstance(pretrain_epochs, bool)
            or not isinstance(pretrain_epochs, int)
            or pretrain_epochs < 1
        ):
            errors.append(
                "paper_strict=true requires integer backbone_pretrain_epochs >= 1"
            )

        # tau and beta are fixed for every strict protocol cell.  The
        # cross-group offset is fixed for ``main`` and all named components
        # except the controls whose declared purpose is to remove it.
        strict_fixed_values = {
            "tau": PAPER_FIXED_VALUES["tau"],
            "beta": PAPER_FIXED_VALUES["beta"],
        }
        if variant in {None, "main", "ablation_full", "ablation_wo_phi",
                       "ablation_wo_sfs", "ablation_wo_lfair",
                       "ablation_lfair_only", "ablation_per_group_epsilon"}:
            strict_fixed_values["delta_eps"] = PAPER_FIXED_VALUES["delta_eps"]
        elif variant == "ungsl_control" or variant == "ablation_wo_offset":
            # Checked below against the declared variant intervention.
            pass
        elif variant == "ablation_offset_sensitivity":
            # Exploratory offset sweeps intentionally vary this value while
            # retaining all other strict-stage guarantees.
            pass
        for key, expected in strict_fixed_values.items():
            raw = values.get(key, expected)
            if isinstance(raw, bool) or not isinstance(raw, Real):
                errors.append(f"paper-strict {key} must be {expected:g}")
            elif abs(float(raw) - expected) > 1e-12:
                errors.append(
                    f"paper-strict {key} is fixed at {expected:g}; got {raw!r}"
                )

        # K=3 is part of the paper definition of U, rather than a tunable
        # hyperparameter.  Rejecting another ensemble size prevents a strict
        # result from being mislabeled as the manuscript method.
        raw_entropy_runs = values.get("entropy_runs", PAPER_ENTROPY_RUNS)
        if (
            isinstance(raw_entropy_runs, bool)
            or not isinstance(raw_entropy_runs, int)
            or raw_entropy_runs != PAPER_ENTROPY_RUNS
        ):
            errors.append(
                "paper-strict entropy_runs must equal the paper ensemble size 3"
            )

        # ``use_sfs`` is the current spelling; ``use_fairdrop`` is the old
        # alias.  Resolve the same precedence as the runtime module and reject
        # a strict config that would silently disable either paper component.
        raw_sfs = _effective_sfs(values)
        if variant not in {"ungsl_control", "ablation_wo_sfs"} \
                and raw_sfs is not True:
            errors.append("paper-strict use_sfs must be enabled for this variant")
        if variant not in {"ungsl_control", "ablation_wo_phi"} \
                and values.get("use_phi", True) is not True:
            errors.append("paper-strict use_phi must be enabled for this variant")

        mode = values.get("fair_mode", "default")
        if mode != "default":
            errors.append("paper-strict FairU-GSL protocol requires fair_mode='default'")
        # Require the exact intervention promised by each checked-in Table 5
        # marker.  This makes a result's label auditable instead of trusting a
        # free-form method name in a schedule.
        if variant == "ungsl_control":
            raw_offset = values.get("delta_eps", 0.0)
            if (
                isinstance(raw_offset, bool)
                or not isinstance(raw_offset, Real)
                or not math.isfinite(float(raw_offset))
                or abs(float(raw_offset)) > 1e-12
            ):
                errors.append("ungsl_control requires delta_eps=0")
            if raw_sfs is not False:
                errors.append("ungsl_control requires use_sfs=false")
            if values.get("use_phi", False) is not False:
                errors.append("ungsl_control requires use_phi=false")
            for key in ("fair_alpha_sp", "fair_alpha_eo", "fair_alpha_struct"):
                raw = values.get(key, 0.0)
                if isinstance(raw, bool) or not isinstance(raw, Real) or abs(float(raw)) > 1e-12:
                    errors.append(f"ungsl_control requires {key}=0")
        elif variant == "ablation_wo_phi" and values.get("use_phi", True) is not False:
            errors.append("ablation_wo_phi requires use_phi=false")
        elif variant == "ablation_wo_sfs" and raw_sfs is not False:
            errors.append("ablation_wo_sfs requires use_sfs=false")
        elif variant == "ablation_wo_offset":
            raw_offset = values.get("delta_eps")
            if isinstance(raw_offset, bool) or not isinstance(raw_offset, Real) \
                    or abs(float(raw_offset)) > 1e-12:
                errors.append("ablation_wo_offset requires delta_eps=0")
        elif variant == "ablation_wo_lfair":
            for key in ("fair_alpha_sp", "fair_alpha_eo"):
                raw = values.get(key, 0.0)
                if (
                    isinstance(raw, bool)
                    or not isinstance(raw, Real)
                    or not math.isfinite(float(raw))
                    or abs(float(raw)) > 1e-12
                ):
                    errors.append(f"ablation_wo_lfair requires {key}=0")
        elif variant == "ablation_lfair_only":
            raw = values.get("fair_alpha_struct", 0.0)
            if (
                isinstance(raw, bool)
                or not isinstance(raw, Real)
                or not math.isfinite(float(raw))
                or abs(float(raw)) > 1e-12
            ):
                errors.append("ablation_lfair_only requires fair_alpha_struct=0")
        elif variant == "ablation_per_group_epsilon":
            if values.get("threshold_scope", "node") != "group":
                errors.append("ablation_per_group_epsilon requires threshold_scope='group'")
        elif variant in {"main", "ablation_full", "ablation_wo_phi",
                         "ablation_wo_sfs", "ablation_wo_lfair",
                         "ablation_lfair_only", "ablation_per_group_epsilon"}:
            if variant != "ablation_wo_offset":
                raw_offset = values.get("delta_eps", PAPER_FIXED_VALUES["delta_eps"])
                if isinstance(raw_offset, bool) or not isinstance(raw_offset, Real) \
                        or abs(float(raw_offset) - PAPER_FIXED_VALUES["delta_eps"]) > 1e-12:
                    errors.append(
                        f"{variant} requires delta_eps={PAPER_FIXED_VALUES['delta_eps']:g}"
                    )

        if variant == "ungsl_control":
            if values.get("threshold_scope", "node") != "node":
                errors.append("ungsl_control requires threshold_scope='node'")
        elif variant not in {"ablation_per_group_epsilon"} \
                and values.get("threshold_scope", "node") != "node":
            errors.append("strict node-epsilon variants require threshold_scope='node'")

        raw_weight = values.get("class_weight_strength", 0.0)
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, Real) \
                or abs(float(raw_weight)) > 1e-12:
            errors.append("paper-strict class_weight_strength must be 0 (ordinary CE)")

        for key in ("adv_weight", "fair_cl_weight", "cf_weight"):
            raw = values.get(key, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, Real):
                errors.append(f"paper-strict {key} must be a JSON number")
            elif float(raw) > 0:
                errors.append(
                    f"paper-strict {key} must be 0 (legacy auxiliary losses are disabled)"
                )

        raw_minority_ratio = values.get("minority_label_ratio", 1.0)
        if (
            isinstance(raw_minority_ratio, bool)
            or not isinstance(raw_minority_ratio, Real)
            or not math.isfinite(float(raw_minority_ratio))
            or float(raw_minority_ratio) <= 0.0
            or float(raw_minority_ratio) > 1.0
        ):
            errors.append("minority_label_ratio must be a finite number in (0, 1]")
        elif float(raw_minority_ratio) < 1.0 - 1e-12:
            errors.append(
                "paper-strict runs cannot use minority_label_ratio < 1; "
                "export the intended fixed split instead"
            )

    mode = values.get("fair_mode", "default")
    if "fair_mode" in allowed and mode not in FAIR_MODES[name]:
        errors.append(
            f"fair_mode {mode!r} is inactive for {name}; choose one of "
            + ", ".join(sorted(FAIR_MODES[name]))
        )

    if mode == "E":
        inactive = sorted(keys & MODE_E_INACTIVE_KEYS)
        if inactive:
            errors.append(
                "fair_mode 'E' replaces these inactive key(s) with "
                "delta_eps_init: " + ", ".join(inactive)
            )
    elif "delta_eps_init" in keys:
        errors.append("delta_eps_init is active only when fair_mode is 'E'")

    if name == "IDGL" and mode == "G":
        raw_graph_fair_weight = values.get("graph_fair_weight", 0.0)
        if isinstance(raw_graph_fair_weight, bool) or not isinstance(
            raw_graph_fair_weight, (int, float)
        ):
            graph_fair_weight = 0.0
            errors.append("IDGL graph_fair_weight must be a JSON number")
        else:
            graph_fair_weight = float(raw_graph_fair_weight)
        if graph_fair_weight <= 0:
            errors.append("IDGL fair_mode 'G' requires graph_fair_weight > 0")
        inactive = sorted(keys & MODE_G_INACTIVE_KEYS)
        if inactive:
            errors.append(
                "IDGL fair_mode 'G' bypasses these FairU gate key(s): "
                + ", ".join(inactive)
            )

    return errors


def effective_config(values: Mapping[str, object]) -> dict[str, object]:
    """Drop parser defaults and legacy keys that cannot affect this backbone."""
    result = dict(values)
    name = normalized_backbone(result.get("backbone"))
    allowed = BACKBONE_CONFIG_KEYS.get(name, frozenset())

    for key in ALL_BACKBONE_CONFIG_KEYS - allowed - SHARED_FAIRU_CONFIG_KEYS:
        result.pop(key, None)
    for key in DEAD_CONFIG_KEYS:
        result.pop(key, None)

    mode = result.get("fair_mode", "default")
    if mode == "E":
        for key in MODE_E_INACTIVE_KEYS:
            result.pop(key, None)
    if name == "IDGL" and mode == "G":
        for key in MODE_G_INACTIVE_KEYS:
            result.pop(key, None)

    return result
