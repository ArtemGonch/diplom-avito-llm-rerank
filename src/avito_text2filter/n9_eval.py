"""Finite-panel sampling and paired estimates for the N9 filter experiment."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import math
import random

import numpy as np
from scipy.stats import hypergeom

from .n7_eval import METRICS, decision, pair_counts
from .n8 import close_families
from .study import evaluate, family_key, filter_key


SEED = 26120991
ARMS = ("v3", "n8", "n9")
PAIRS = (("v3", "n8"), ("v3", "n9"), ("n8", "n9"))
SCOPE_NAMES = ("families", "traffic")
NUMERATORS = (0, 0, 3, 4)
DENOMINATORS = (1, 2, 6, 5)


def make_panel(counts, excluded, *, seed=SEED):
    """Freeze one frequency-proportional spelling for every eligible family."""
    excluded = set(excluded)
    families = close_families(set(counts) | excluded)
    excluded_near = {families[query] for query in excluded}
    variants = defaultdict(Counter)
    for query, count in counts.items():
        key = families[query]
        if key and count > 0:
            variants[key][query] += count
    frequencies = {key: values.total() for key, values in variants.items()}
    ranked = sorted(variants, key=lambda key: (-frequencies[key], key))
    rng = random.Random(seed)
    panel = []
    for rank, key in enumerate(ranked):
        if key in excluded_near:
            continue
        if rank < 400:
            frequency_bin = "head"
        elif rank < 4000:
            frequency_bin = "torso"
        else:
            frequency_bin = "repeat_tail" if frequencies[key] > 1 else "singleton"
        texts, weights = zip(*sorted(variants[key].items()), strict=True)
        query = rng.choices(texts, weights=weights, k=1)[0]
        panel.append({
            "id": sha256(f"usedcars-n9\0{key}".encode()).hexdigest()[:24],
            "split": "test", "query": query, "near": key, "family_key": family_key(query),
            "query_sha256": sha256(query.encode()).hexdigest(),
            "study": {"stratum": frequency_bin, "family_count": frequencies[key]},
        })
    return panel


def _index(rows, expected=None):
    rows = list(rows)
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or (expected is not None and indexed.keys() != expected):
        raise ValueError("Expected exactly one row for every manifest family")
    return indexed


def _keys(row):
    return {filter_key(field) for field in row["filters"]}


def assign_strata(panel, arms):
    ids = _index(panel).keys()
    predictions = {arm: _index(arms[arm], ids) for arm in ARMS}
    result = []
    for row in panel:
        uid = row["id"]
        base, prior, candidate = [_keys(predictions[arm][uid]) for arm in ARMS]
        role = "risk" if not base and candidate else "equal" if base == prior == candidate else "disagree"
        study = row["study"]
        frequency_bin = study["stratum"].split(":", 1)[0]
        result.append({**row, "study": {**study, "stratum": f"{frequency_bin}:{role}"}})
    return result


def _role(stratum):
    return stratum.rsplit(":", 1)[-1]


def allocate_panel(panel, size, *, minimum=20):
    """Use 3/8 of the sample for changes, transferring unfilled quotas."""
    sizes = Counter(row["study"]["stratum"] for row in panel)
    frequency = Counter()
    for row in panel:
        frequency[row["study"]["stratum"]] += row["study"]["family_count"]
    if set(map(_role, sizes)) - {"risk", "disagree", "equal"} or minimum < 1:
        raise ValueError("Stratify the full panel before allocation")
    budgets = {key: min(count, minimum) for key, count in sizes.items()}
    if not sum(budgets.values()) <= size <= len(panel):
        raise ValueError("The sampling budget must cover all nonempty strata")
    changed = {key for key in sizes if _role(key) != "equal"}
    unchanged = set(sizes) - changed
    changed_target = 3 * size // 8
    changed_target = min(sum(sizes[key] for key in changed),
                         max(changed_target, size - sum(sizes[key] for key in unchanged),
                             sum(budgets[key] for key in changed)))
    changed_target = min(changed_target, size - sum(budgets[key] for key in unchanged))
    for group, target in ((changed, changed_target), (unchanged, size - changed_target)):
        group_size = sum(sizes[key] for key in group)
        for _ in range(target - sum(budgets[key] for key in group)):
            # Hamilton-style allocation with minimum and capacity among nonempty bins.
            best = max((key for key in group if budgets[key] < sizes[key]),
                       key=lambda key: (target * sizes[key] / group_size - budgets[key], key))
            budgets[best] += 1
    return {key: {"families": sizes[key], "events": frequency[key], "test": budgets[key]}
            for key in sorted(sizes)}


def sample_panel(panel, design, *, seed=SEED + 1):
    groups = defaultdict(list)
    for row in panel:
        groups[row["study"]["stratum"]].append(row)
    if groups.keys() != design.keys():
        raise ValueError("Allocation differs from the frozen panel")
    rng = random.Random(seed)
    selection = []
    for key, limits in sorted(design.items()):
        group = sorted(groups[key], key=lambda row: row["id"])
        population, size = limits["families"], limits["test"]
        if len(group) != population or not 1 <= size <= population:
            raise ValueError("Invalid allocation")
        for row in rng.sample(group, size):
            selection.append({**row, "study": {**row["study"], "probability": size / population}})
    rng.shuffle(selection)
    return selection


@lru_cache(maxsize=16384)
def exact_count_interval(population, sampled, observed, tail=.025):
    """Invert hypergeometric tails for the unknown count in a finite population."""
    if not 0 <= observed <= sampled <= population or not 0 < tail < 1:
        raise ValueError("Invalid hypergeometric parameters")
    first, last = observed, population - sampled + observed
    if first == last:
        return first, last
    left, right = first, last
    while left < right:
        middle = (left + right) // 2
        if hypergeom.sf(observed - 1, population, middle, sampled) < tail:
            left = middle + 1
        else:
            right = middle
    lower = left
    left, right = first, last
    while left < right:
        middle = (left + right + 1) // 2
        if hypergeom.cdf(observed, population, middle, sampled) < tail:
            right = middle - 1
        else:
            left = middle
    return lower, left


def _false_upper(groups, design):
    risk = [key for key in design if _role(key) == "risk"]
    # Each numerator is a subset of clean empty gold. The denominator uses every stratum.
    tail = .05 / (len(design) + len(risk))
    lower = upper = 0
    for key, d in design.items():
        population, size = d["families"], d["test"]
        empties, harm = groups[key]
        lower += exact_count_interval(population, size, empties, tail)[0]
        if key in risk:
            upper += exact_count_interval(population, size, harm, tail)[1]
        elif harm:
            raise ValueError("Unstratified baseline-empty candidate-nonempty case")
    return min(1., upper / lower) if lower else None


def _model_counts(gold, arms, manifest):
    ids = _index(manifest).keys()
    refs = _index(gold, ids)
    predictions = {arm: _index(arms[arm], ids) for arm in ARMS}
    groups = defaultdict(list)
    for record in manifest:
        uid = record["id"]
        expected = _keys(refs[uid])
        observed = [
            (*pair_counts(expected, _keys(predictions[arm][uid])), 1)
            for arm in ARMS
        ]
        groups[record["study"]["stratum"]].append(
            (observed, refs[uid]["intent"] != "parts", record["study"]["family_count"])
        )
    return groups


def _valid_design(groups, manifest, design):
    if groups.keys() != design.keys():
        raise ValueError("All design strata must be represented")
    for key, records in groups.items():
        population, size = design[key]["families"], design[key]["test"]
        if not len(records) == size <= population or (size < 2 and size != population):
            raise ValueError("Expected sample sizes of the frozen design (non-census needs at least two)")
    for record in manifest:
        study = record["study"]
        d = design[study["stratum"]]
        if not math.isclose(study["probability"], d["test"] / d["families"], abs_tol=0, rel_tol=1e-12):
            raise ValueError("Inclusion probability differs from the frozen design")


def _replicate_multipliers(size, population, draws, rng):
    if size == population:
        return np.ones((draws, size))
    counts = rng.multinomial(size - 1, np.full(size, 1 / size), size=draws)
    return 1 + math.sqrt(1 - size / population) * (counts * (size / (size - 1)) - 1)


def _ratio_matrix(counts):
    num = np.take(counts, NUMERATORS, axis=-1)
    den = np.take(counts, DENOMINATORS, axis=-1)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den != 0)


def _supported_intervals(points, draws, left, right, census):
    def describe(index, metric):
        valid = draws[np.isfinite(draws[:, index]), index]
        if index == 0:
            support = (left[:, 1] + right[:, 1]) > 0
            changed = np.any(left[:, :2] != right[:, :2], axis=1)
        elif index == 1:
            support = left[:, 2] > 0
            changed = left[:, 0] != right[:, 0]
        elif index == 2:
            support = left[:, 6] > 0
            changed = left[:, 3] != right[:, 3]
        else:
            support = left[:, 5] > 0
            changed = left[:, 4] != right[:, 4]
        n, discordant = int(support.sum()), int((changed & support).sum())
        interval = None
        if len(valid) >= .95 * len(draws) and (census or (n >= 30 and discordant >= 5)):
            interval = np.quantile(valid, [.025, .975]).tolist()
        return metric, {
            "delta": float(points[index]) if np.isfinite(points[index]) else None,
            "ci95": interval, "support": n, "discordant": discordant, "valid_replicates": len(valid),
        }
    return dict(describe(index, metric) for index, metric in enumerate(METRICS))


def compare(gold, arms, manifest, design, *, draws=5000, seed=SEED + 2):
    """Report weighted original and clean totals using shared paired resampling."""
    groups = _model_counts(gold, arms, manifest)
    _valid_design(groups, manifest, design)
    if draws < 1:
        raise ValueError("Specify a positive number of replicates")
    census = all(d["test"] == d["families"] for d in design.values())
    rng = np.random.default_rng(seed)
    multipliers = {key: _replicate_multipliers(d["test"], d["families"], draws, rng)
                   for key, d in sorted(design.items())}
    result = {}
    for scope in ("clean", "original"):
        known_ids = {row["id"] for row in gold if scope == "original" or row["intent"] != "parts"}
        labels = [r for r in gold if r["id"] in known_ids]
        eligible = [{**r, "split": "test"} for r in manifest if r["id"] in known_ids]
        models = {
            arm: evaluate(labels, [r for r in arms[arm] if r["id"] in known_ids], eligible)
            for arm in ARMS
        } if known_ids else {}
        summaries = {"support": len(known_ids), "models": models, "deltas_vs_v3": {}, "deltas_vs_n8": {}}
        bounds = {}
        point = np.zeros((2, len(ARMS), 7))
        sampled = np.zeros((draws, 2, len(ARMS), 7))
        support_counts = []
        for key, rows in groups.items():
            raw, clean, frequency = zip(*rows, strict=True)
            data = np.asarray(raw)
            if scope == "clean":
                data = data * np.asarray(clean)[:, None, None]
            support_counts.append(data)
            bounds[key] = (int(data[:, 0, 5].sum()), int((data[:, 2, 4] > data[:, 0, 4]).sum()))
            d = design[key]
            weight = np.asarray([np.ones(len(rows)), frequency]).T * (d["families"] / d["test"])
            products = weight[:, :, None, None] * data[:, None, :, :]
            point += products.sum(axis=0)
            sampled += (multipliers[key] @ products.reshape(len(rows), -1)).reshape(sampled.shape)
        estimates, intervals = _ratio_matrix(point), _ratio_matrix(sampled)
        support_counts = np.concatenate(support_counts)
        for control, candidate in PAIRS:
            i, j = ARMS.index(control), ARMS.index(candidate)
            summaries[f"deltas_vs_{control}"][candidate] = {
                name: _supported_intervals(estimates[scope_index, j] - estimates[scope_index, i],
                                           intervals[:, scope_index, j] - intervals[:, scope_index, i],
                                           support_counts[:, i], support_counts[:, j], census)
                for scope_index, name in enumerate(SCOPE_NAMES)
            }
        approval_metrics = dict(summaries["deltas_vs_v3"]["n9"]["families"])
        upper = _false_upper(bounds, design)
        approval_metrics["false_apply_on_empty"] = {"ci95": [None, upper] if upper is not None else None}
        summaries["false_apply_upper"] = upper
        summaries["decision"] = decision(approval_metrics)
        secondary = summaries["deltas_vs_n8"]["n9"]["families"]
        precision, recall = (secondary[k]["ci95"] for k in ("filter_precision", "filter_recall"))
        summaries["better_than_n8"] = bool(
            summaries["decision"]["winner"] == "challenger"
            and precision and recall and precision[0] > 0 and recall[0] >= -.01
        )
        result[scope] = summaries
    return result


def _forecast_shape(dev, rows, key, *, stress_empty=False):
    """Plug-in outcome distribution, with a rare-error prior for risk strata."""
    role = _role(key)
    local = dev.get(key, [])
    source = local if len(local) >= 5 else rows
    if not source:
        return None
    data = np.asarray([observed if clean else np.zeros((3, 7)) for (observed, clean, _), _ in source], dtype=int)
    weights = np.asarray([weight for _, weight in source])
    patterns, indices = np.unique(data, axis=0, return_inverse=True)
    probability = np.bincount(indices, weights=weights) / weights.sum()
    if role == "risk":
        harm = patterns[:, 2, 4] > patterns[:, 0, 4]
        rate = probability[harm].sum()
        # Even with no observed harm, retain a half pseudo-observation of harm.
        effective = weights.sum()**2 / np.square(weights).sum()
        target = (rate * effective + .5) / (effective + 1)
        if stress_empty:
            target = min(1., target + .05)
        if not harm.any():
            empty_v3 = [0, 0, 0, 1, 0, 1, 1]
            empty_n9 = [0, 1, 0, 0, 1, 1, 1]
            patterns = np.concatenate([patterns, [[empty_v3, empty_v3, empty_n9]]])
            probability = np.append(probability, 0.)
            harm = np.append(harm, True)
            probability[-1] = target
        elif rate < 1:
            probability[harm] *= target / rate
        if rate < 1:
            probability[~harm] *= (1 - target) / (1 - rate)
    return patterns, probability / probability.sum()


def _forecast_total(patterns, probability, population):
    planned = probability * population
    totals = np.floor(planned).astype(int)
    totals[np.argsort(-np.remainder(planned, 1), kind="stable")[: population - totals.sum()]] += 1
    return totals


def _planned_intervals(values, total, design, pair):
    point = _ratio_matrix(total)
    left, right = pair
    delta = point[right] - point[left]
    variance = np.zeros(len(METRICS))
    discordant = np.zeros(len(METRICS))
    support = np.zeros(len(METRICS))
    for key, (patterns, count) in values.items():
        d = design[key]
        size, population = d["test"], d["families"]
        left_raw, right_raw = patterns[:, left], patterns[:, right]
        filtered = (left_raw[:, 1] + right_raw[:, 1]) > 0
        expected, clean, empty = (left_raw[:, j] > 0 for j in (2, 6, 5))
        support += count @ np.column_stack((filtered, expected, clean, empty))
        changed = np.column_stack((np.any(left_raw[:, :2] != right_raw[:, :2], axis=1),
                                   left_raw[:, 0] != right_raw[:, 0],
                                   left_raw[:, 3] != right_raw[:, 3],
                                   left_raw[:, 4] != right_raw[:, 4]))
        discordant += count @ changed
        if size == population:
            continue
        den = np.take(total, DENOMINATORS, axis=-1)
        numer = np.take(patterns, NUMERATORS, axis=-1)
        denom = np.take(patterns, DENOMINATORS, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            influence = (numer - denom * point) / den
        paired = influence[:, right] - influence[:, left]
        average = count @ paired / size
        within = count @ np.square(paired - average) / (size - 1)
        variance += (1 - size / population) * population**2 * within / size
    is_census = all(d["test"] == d["families"] for d in design.values())
    supported = np.isfinite(delta) & (is_census | ((support >= 30) & (discordant >= 5)))
    width = 1.96 * np.sqrt(variance)
    return delta, width, supported


def power_projection(gold, arms, dev_manifest, design, *, draws=300, seed=SEED + 3):
    """Project joint gate passing before annotation using a finite pseudo-population.

    Within-stratum outcomes are drawn from development labels. The assumed recall
    effect is +2 pp. Precision and empty-query sensitivity scenarios expose how
    these assumptions affect the probability of passing all four gates together.
    """
    strata = assign_strata(dev_manifest, arms)
    grouped = _model_counts(gold, arms, strata)
    inverse = defaultdict(list)
    for row in strata:
        study = row["study"]
        inverse[study["stratum"]].append(1 / study["probability"])
    dev = {key: list(zip(rows, inverse[key], strict=True)) for key, rows in grouped.items()}
    pooled = {role: [row for key, rows in dev.items() if _role(key) == role for row in rows]
              for role in ("risk", "equal", "disagree")}
    no_support = [key for key, d in design.items()
                  if d["families"] and not pooled[_role(key)]]
    if no_support:
        return {"joint_pass": None, "confidence": "insufficient_development_support",
                "missing_strata": sorted(no_support)}
    if draws < 1:
        raise ValueError("Specify a positive number of projected trials")
    rng = np.random.default_rng(seed)
    scenarios = {}
    for scenario in ("expected", "precision_equal", "higher_empty_risk"):
        population = {}
        total = np.zeros((len(ARMS), 7))
        for key, d in sorted(design.items()):
            patterns, prob = _forecast_shape(dev, pooled[_role(key)], key,
                                             stress_empty=scenario == "higher_empty_risk")
            counts = _forecast_total(patterns, prob, d["families"])
            population[key] = patterns, counts
            total += np.einsum("i,ijk->jk", counts, patterns)
        ratios = _ratio_matrix(total)
        center = ratios[2] - ratios[0]
        shift = np.zeros(len(METRICS))
        shift[1] = .02 - center[1]
        if scenario == "precision_equal":
            shift[0] = -center[0]
        joint = secondary = 0
        passes = np.zeros(len(METRICS), dtype=int)
        for _ in range(draws):
            sampled = {}
            totals = np.zeros((len(ARMS), 7))
            bound_inputs = {}
            for key, (patterns, count) in population.items():
                d = design[key]
                size, population_size = d["test"], d["families"]
                selected = (count if size == population_size else
                            rng.multivariate_hypergeometric(count, size, method="marginals"))
                sampled[key] = patterns, selected
                totals += np.einsum("i,ijk->jk", selected, patterns) * (population_size / size)
                bound_inputs[key] = (int(selected @ patterns[:, 0, 5]),
                                     int(selected @ (patterns[:, 2, 4] > patterns[:, 0, 4])))
            delta, width, allowed = _planned_intervals(sampled, totals, design, (0, 2))
            lower = delta + shift - width
            upper = _false_upper(bound_inputs, design)
            checks = np.array([allowed[0] and lower[0] >= -.01, allowed[1] and lower[1] > 0,
                               allowed[2] and lower[2] >= -.01, upper is not None and upper <= .01])
            passes += checks
            joint += bool(checks.all())
            incremental, width, valid = _planned_intervals(sampled, totals, design, (1, 2))
            secondary += bool(valid[0] and valid[1]
                              and incremental[0] - width[0] > 0 and incremental[1] - width[1] >= -.01)
        scenarios[scenario] = {"joint_pass": joint / draws, "n9_vs_n8_pass": secondary / draws,
                               "pass_by_metric": dict(zip(METRICS, (passes / draws).tolist(), strict=True)),
                               "center_used": dict(zip(METRICS, [
                                   float(center[i] + shift[i]) if np.isfinite(center[i]) else None
                                   for i in range(len(METRICS))], strict=True))}
    return {"joint_pass": scenarios["expected"]["joint_pass"], "draws": draws, "scenarios": scenarios,
            "confidence": "approximate", "borrowed_strata": sorted(key for key in design if len(dev.get(key, [])) < 5),
            "method": "Finite empirical strata, rare-harm smoothing, delta-method planning intervals, exact empty guard"}
