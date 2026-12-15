# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Make entropy optional in the pinned VeRL old-logprob phase only.

Keep native batching, scoring and training flow. The top-level Q38 config key
defaults to True for historical recipes; actor-update entropy is independent.
Exact source anchors fail closed if the upstream compatibility seam changes.
"""
import inspect
import linecache
import re
import textwrap


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Q38 old-logprob entropy seam does not match pinned VeRL")
    return source.replace(old, new, 1)


def _compile(original, source):
    filename = f"{__file__}:{original.__name__}"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {}
    exec(compile(source, filename, "exec"), original.__globals__, namespace)
    function = namespace[original.__name__]
    function._qwen38_optional_old_entropy = True
    return function


def install_optional_old_entropy():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    old = RayPPOTrainer._compute_old_log_prob
    if getattr(old, "_qwen38_optional_old_entropy", False):
        return
    source = textwrap.dedent(inspect.getsource(old))
    source = _replace_once(
        source, "calculate_entropy=True,",
        'calculate_entropy=self.config.get("qwen38_old_log_prob_calculate_entropy", True),',
    )
    source = _replace_once(
        source, "entropy = no_padding_2_padding(entropy, batch_td)",
        "entropy = no_padding_2_padding(entropy, batch_td) if entropy is not None else None",
    )
    source = _replace_once(
        source,
        'result = {"old_log_probs": log_probs.float(), "entropys": entropy.float()}',
        'result = {"old_log_probs": log_probs.float()}\n'
        '    if entropy is not None:\n'
        '        result["entropys"] = entropy.float()',
    )
    fit = RayPPOTrainer.fit
    fit_source = textwrap.dedent(inspect.getsource(fit))
    anchor = re.search(r'^( +)entropys = old_log_prob\.batch\["entropys"\]$',
                       fit_source, re.MULTILINE)
    if anchor is None:
        raise RuntimeError("Q38 old entropy consumer does not match pinned VeRL")
    indent = anchor.group(1)
    start = anchor.start()
    end_anchor = indent + 'old_log_prob.batch.pop("entropys")\n'
    end = fit_source.index(end_anchor, start) + len(end_anchor)
    block = fit_source[start:end]
    fit_source = _replace_once(
        fit_source, block,
        indent + 'metrics["perf/mfu/actor_infer"] = old_log_prob_mfu\n'
        + indent + 'if "entropys" in old_log_prob.batch:\n'
        + textwrap.indent(block, "    "),
    )
    # Compile both before installing either, so an upstream mismatch is atomic.
    new_old, new_fit = _compile(old, source), _compile(fit, fit_source)
    RayPPOTrainer._compute_old_log_prob = new_old
    RayPPOTrainer.fit = new_fit
