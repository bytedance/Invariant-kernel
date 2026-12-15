# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for entry/rl/datasets/mmr1.py filtering, normalization, and rule grading."""

from __future__ import annotations

import math

import pytest

from entry.rl.datasets.mmr1 import (
    MMR1_DECIMAL_ABS_TOL,
    MMR1_DECIMAL_REL_TOL,
    _UNIT_SPECS,
    _decimal_approx_equal,
    _eval_constant_math_float,
    _is_pure_decimal_literal,
    _match_unit,
    acc_reward,
    boxed_format_reward,
    classify_and_canonicalize_mmr1_answer,
    compute_boxed_score,
    normalize_mmr1_answer,
    question_specifies_precision,
    split_trailing_unit,
)


def _assert_no_failures(failures: list[str], label: str) -> None:
    assert not failures, f"{len(failures)} {label} failure(s):\n  " + "\n  ".join(failures)


class TestClassifyAndCanonicalizeMmr1Answer:
    def test_keeps_and_canonicalizes_all_six_buckets(self) -> None:
        cases = (
            # 1) single_letter_mc
            ("A", "single_letter_mc", "A"),
            ("H", "single_letter_mc", "H"),
            ("C.", "single_letter_mc", "C"),
            ("(D)", "single_letter_mc", "D"),
            ("$B$", "single_letter_mc", "B"),
            # 2) prefix_mc
            ("Graph C", "prefix_mc", "C"),
            ("Figure A", "prefix_mc", "A"),
            ("Option B.", "prefix_mc", "B"),
            ("Choice D", "prefix_mc", "D"),
            ("Box E", "prefix_mc", "E"),
            ("Answer F.", "prefix_mc", "F"),
            ("Option (B)", "prefix_mc", "B"),
            ("Option d.", "prefix_mc", "D"),
            # 3) yes_no_bool
            ("Yes", "yes_no_bool", "yes"),
            ("No.", "yes_no_bool", "no"),
            ("No!", "yes_no_bool", "no"),
            ("True", "yes_no_bool", "true"),
            ("FALSE.", "yes_no_bool", "false"),
            # 4) plain_number
            ("0", "plain_number", "0"),
            ("-42", "plain_number", "-42"),
            ("3.14159", "plain_number", "3.14159"),
            ("1,250", "plain_number", "1,250"),
            ("42.", "plain_number", "42"),
            ("50%", "plain_number", "50%"),
            (r"25\%", "plain_number", "25%"),
            ("$100$", "plain_number", "100"),
            # 5) num_plus_unit
            ("61°", "num_plus_unit", r"61^\circ"),
            (r"$$61^{\circ}$$", "num_plus_unit", r"61^\circ"),
            ("61 degrees", "num_plus_unit", r"61^\circ"),
            ("61 deg", "num_plus_unit", r"61^\circ"),
            ("61 degree", "num_plus_unit", r"61^\circ"),
            (r"$40 \mathrm{~cm}$", "num_plus_unit", "40 cm"),
            (r"$1 \mathrm{~cm}^{2}$", "num_plus_unit", "1 cm^2"),
            (r"48 $\mathrm{m}^{2}$", "num_plus_unit", "48 m^2"),
            (r"12 \text{ cm}", "num_plus_unit", "12 cm"),
            ("0.3s", "num_plus_unit", "0.3 s"),
            ("10N", "num_plus_unit", "10 N"),
            ("1.8 mol", "num_plus_unit", "1.8 mol"),
            ("1×10³ W", "num_plus_unit", r"1\times 10^3 W"),
            ("2.5×10³ kg/m³", "num_plus_unit", r"2.5\times 10^3 kg/m^3"),
            ("0.75 m/s²", "num_plus_unit", "0.75 m/s^2"),
            ("1.2 × 10⁻⁷ m", "num_plus_unit", r"1.2 \times 10^{-7} m"),
            ("15 units", "num_plus_unit", "15 units"),
            ("20 meters", "num_plus_unit", "20 m"),
            ("30 inches", "num_plus_unit", "30 in"),
            ("30 in", "num_plus_unit", "30 in"),
            # 6) clean_math_expr
            (r"\( x \geq 1 \)", "clean_math_expr", r"x \geq 1"),
            ("48π (approximately 150.8).", "clean_math_expr", r"48\pi"),
            ("864√2 or approximately 1221.88.", "clean_math_expr", r"864\sqrt{2}"),
            (
                r"27\sqrt{2}+18\sqrt{6} (approximately 82.27)",
                "clean_math_expr",
                r"27\sqrt{2}+18\sqrt{6}",
            ),
            ("√(3)/2", "clean_math_expr", r"\sqrt{3}/2"),
            (r"\textit{n}≤6", "clean_math_expr", r"n\leq 6"),
            ("(-∞, -1]", "clean_math_expr", r"(-\infty, -1]"),
            ("(-1, 0) ∪ (1, +∞)", "clean_math_expr", r"(-1, 0) \cup (1, +\infty)"),
            ("x = 5/4", "clean_math_expr", "x = 5/4"),
            ("a = -3", "clean_math_expr", "a = -3"),
            ("P = IU", "clean_math_expr", "P = IU"),
            ("2m + 1", "clean_math_expr", "2m + 1"),
            (r"338\pi", "clean_math_expr", r"338\pi"),
            (r"\frac{3c}{\sqrt{13}a}", "clean_math_expr", r"\frac{3c}{\sqrt{13}a}"),
            ("(3, -2)", "clean_math_expr", "(3, -2)"),
            ("3∶2", "clean_math_expr", "3:2"),
        )
        failures: list[str] = []
        for raw, expected_cat, expected_canon in cases:
            cat, canon = classify_and_canonicalize_mmr1_answer(raw)
            if (cat, canon) != (expected_cat, expected_canon):
                failures.append(
                    f"raw={raw!r}: got ({cat!r}, {canon!r}), expected ({expected_cat!r}, {expected_canon!r})"
                )
        _assert_no_failures(failures, "bucket classification")

    def test_rejects_ungradable_and_ambiguous_answers(self) -> None:
        cases = (
            "",
            "   ",
            # Substring false positives ("pi", "sin", "in", etc.) & open prose
            "Pinterest",
            "caterpillar",
            "Spinner",
            "more spiders",
            "It is inhaling",
            "Approximately 4163.26.",
            "No solution.",
            "Yes, lines are parallel.",
            "Option B is incorrect.",
            "Option C ($98$).",
            "Option C in the text.",
            # Geometry congruence proofs
            "∠AEB = ∠ADC",
            "CF∥BE",
            "△ABC ≌ △DEF",
            "AB = CD",
            "AC - BC = BD - BC",
            # En/em-dash ranges & fiscal years / clock times
            "20–25 mg/L",
            "0.1–2 micrometers",
            "4.0—4.5",
            "2005/06",
            "2009-2012",
            "4:00 PM",
            # Mixed choice + value
            "C. 4π",
            "A) Figure a)",
            "B. 12",
            "(D)$994$",
            # Multi-equation / multi-assignment / multi-part / unjoined parens
            "a=1, b=5",
            r"\textit{a}=1, \textit{b}=5",
            "a = 1 = b",
            "a < 0, b > 0",
            "(m-4) (m-4)×18+6",
            "(1) 100, (2) -1011448",
            "2009, 2010",
            "±4; -3",
            "x = 1\ny = 2",
            # HTML tags & circled numerals
            "ρ<sub>A</sub> < ρ<sub>B</sub>",
            "1.75 mol·L<sup>－1</sup>",
            "x<br>y",
            "① Spinner C",
            "①, ③, ④",
            # Genetics / pedigree & excessive length
            "II-5",
            "AA:Aa:aa=1:2:1",
            "x + " * 25 + "1",
        )
        failures: list[str] = []
        for raw in cases:
            cat, canon = classify_and_canonicalize_mmr1_answer(raw)
            if cat is not None or canon is not None:
                failures.append(f"Unexpectedly kept {raw!r} as ({cat!r}, {canon!r})")
        _assert_no_failures(failures, "rejection")


class TestSplitTrailingUnitAndAlgebraicSafety:
    def test_splits_valid_units(self) -> None:
        cases = (
            ("1.8 mol", "1.8", "mol"),
            ("0.3 s", "0.3", "s"),
            ("0.3s", "0.3", "s"),
            ("10N", "10", "N"),
            ("10 N", "10", "N"),
            (r"61^\circ", "61", "deg"),
            (r"61^{\circ}", "61", "deg"),
            ("61 degrees", "61", "deg"),
            ("61 deg", "61", "deg"),
            (r"1\times 10^3 W", r"1\times 10^3", "W"),
            (r"2.5\times 10^3 kg/m^3", r"2.5\times 10^3", "kg/m^3"),
            ("14 cm^2", "14", "cm^2"),
            ("14 square cm", "14", "cm^2"),
            ("12 m/s^2", "12", "m/s^2"),
            ("5 rad/s", "5", "rad/s"),
            ("15 units", "15", "units"),
            (r"\frac{\pi}{6} cm^2", r"\frac{\pi}{6}", "cm^2"),
        )
        failures: list[str] = []
        for expr, expected_val, expected_unit in cases:
            val, unit = split_trailing_unit(expr)
            if (val, unit) != (expected_val, expected_unit):
                failures.append(
                    f"expr={expr!r}: got ({val!r}, {unit!r}), expected ({expected_val!r}, {expected_unit!r})"
                )
        _assert_no_failures(failures, "split_trailing_unit")

    def test_never_strips_algebraic_variables(self) -> None:
        cases = (
            "P = IU",
            "P = I V",
            "W = F s",
            "F = m a",
            "3a",
            "2m + 1",
            "x + 2m",
            "a + m",
            r"338\pi",
            r"\frac{3c}{\sqrt{13}a}",
            "A",
            "x = 5/4",
            "a = -3",
        )
        failures: list[str] = []
        for expr in cases:
            val, unit = split_trailing_unit(expr)
            if val != expr or unit is not None:
                failures.append(f"expr={expr!r}: got ({val!r}, {unit!r}), expected ({expr!r}, None)")
        _assert_no_failures(failures, "algebraic safety")

    def test_every_unit_spec_display_unit_round_trips(self) -> None:
        assert len(_UNIT_SPECS) > 0
        failures: list[str] = []
        for pat, canon, disp in _UNIT_SPECS:
            tag = f"{canon}:{pat} (disp={disp!r})"
            matched = _match_unit(disp)
            if matched != (canon, disp):
                failures.append(f"{tag}: _match_unit={matched!r}, expected {(canon, disp)!r}")
            sample_canon = f"30{disp}" if disp == r"^\circ" else f"30 {disp}"
            split_res = split_trailing_unit(sample_canon)
            if split_res != ("30", canon):
                failures.append(f"{tag}: split_trailing_unit({sample_canon!r})={split_res!r}, expected {('30', canon)!r}")
            cls_res = classify_and_canonicalize_mmr1_answer(sample_canon)
            if cls_res != ("num_plus_unit", sample_canon):
                failures.append(
                    f"{tag}: classify({sample_canon!r})={cls_res!r}, expected {('num_plus_unit', sample_canon)!r}"
                )
            bare_score = acc_reward(r"\boxed{30}", sample_canon)
            if bare_score != 1.0:
                failures.append(f"{tag}: acc_reward(\\boxed{{30}}, {sample_canon!r})={bare_score!r}, expected 1.0")
            full_score = acc_reward(f"\\boxed{{{sample_canon}}}", sample_canon)
            if full_score != 1.0:
                failures.append(
                    f"{tag}: acc_reward(\\boxed{{{sample_canon}}}, {sample_canon!r})={full_score!r}, expected 1.0"
                )
        _assert_no_failures(failures, "_UNIT_SPECS round-trip")


class TestMmr1GraderEquivalencesAndNegativeControls:
    def test_positive_equivalences(self) -> None:
        cases = (
            # Unit omissions & equivalent unit spellings
            ("1.8", "1.8 mol"),
            ("1.8 mol", "1.8 mol"),
            ("0.3", "0.3 s"),
            ("0.3s", "0.3 s"),
            ("0.3 seconds", "0.3 s"),
            ("1000", r"1\times 10^3 W"),
            ("1000 W", r"1\times 10^3 W"),
            (r"1\times 10^3", r"1\times 10^3 W"),
            ("2500", r"2.5\times 10^3 kg/m^3"),
            ("2500 kg/m^3", r"2.5\times 10^3 kg/m^3"),
            ("61", r"61^\circ"),
            (r"61^{\circ}", r"61^\circ"),
            ("61 degrees", r"61^\circ"),
            ("61 deg", r"61^\circ"),
            # Single-letter "=" assignment equivalence (one-sided concrete RHS & symmetric same-var)
            ("1.25", "x = 5/4"),
            ("5/4", "x = 5/4"),
            ("x = 1.25", "x = 5/4"),
            ("x = 2.0", "x = 2"),
            ("6.5", "x = 6.5m"),
            ("6.5 m", "x = 6.5m"),
            ("-3", "a = -3"),
            ("a = -3", "-3"),
            # Unit raw-vs-canonical round-trip including inches -> in
            ("30", "30 in"),
            ("30 inches", "30 in"),
            ("30 in", "30 inches"),
            # Multiple-choice & punctuation normalization
            ("C", "Graph C"),
            ("Option C.", "Graph C"),
            ("A.", "A"),
            ("B", "Option B."),
            # Trailing "(approximately ...)" & exact math
            (r"27\sqrt{2}+18\sqrt{6}", r"27\sqrt{2}+18\sqrt{6} (approximately 82.27)"),
            (r"27\sqrt{2} + 18\sqrt{6}", r"27\sqrt{2}+18\sqrt{6}"),
            # Algebraic formulas self-match
            ("2m + 1", "2m + 1"),
            ("P = IU", "P = IU"),
            (r"\frac{3c}{\sqrt{13}a}", r"\frac{3c}{\sqrt{13}a}"),
        )
        failures: list[str] = []
        for pred, gt in cases:
            score = acc_reward(f"The answer is \\boxed{{{pred}}}.", gt)
            if score != 1.0:
                failures.append(f"pred={pred!r}, gt={gt!r}: got {score!r}, expected 1.0")
        _assert_no_failures(failures, "positive equivalence")

    def test_negative_controls(self) -> None:
        cases = (
            ("1.9", "1.8 mol"),
            ("1.8 kg", "1.8 mol"),
            ("1.8 cm", "1.8 cm^2"),
            ("2000", r"1\times 10^3 W"),
            ("1000 kg", r"1\times 10^3 W"),
            ("0.25", "x = 5/4"),
            ("y = 1.25", "x = 5/4"),
            ("y = 5/4", "x = 5/4"),
            ("6.5 kg", "x = 6.5m"),
            ("F", "G = F"),
            ("IU", "P = IU"),
            ("b", "a = b"),
            ("b > c", "a = b > c"),
            ("2m", "2"),
            ("2 + 1", "2m + 1"),
            ("2m + 1", "3"),
            ("P = I", "P = IU"),
            ("3", "3a"),
            ("338", r"338\pi"),
            ("B", "Graph C"),
            ("no", "yes"),
        )
        failures: list[str] = []
        for pred, gt in cases:
            score = acc_reward(f"\\boxed{{{pred}}}", gt)
            if score != 0.0:
                failures.append(f"pred={pred!r}, gt={gt!r}: got {score!r}, expected 0.0")
        _assert_no_failures(failures, "negative control")

    def test_normalize_mmr1_answer_symmetry(self) -> None:
        assert normalize_mmr1_answer("Graph C") == "C"
        assert normalize_mmr1_answer("Option B.") == "B"
        assert normalize_mmr1_answer("A.") == "A"
        assert normalize_mmr1_answer(r"$61^{\circ}$") == r"61^\circ"
        assert normalize_mmr1_answer(r"$40 \mathrm{~cm}$") == "40 cm"

    def test_compute_boxed_score_contract(self) -> None:
        ok = compute_boxed_score("MMR1/MMR1-RL", r"<think>work</think>\boxed{1000}", r"1\times 10^3 W")
        assert ok == {"score": 1.0, "acc": 1.0, "format": 1.0}

        wrong_boxed = compute_boxed_score(
            "MMR1/MMR1-RL", r"\boxed{2000}", r"1\times 10^3 W", format_score=0.1
        )
        assert wrong_boxed == {"score": pytest.approx(0.1), "acc": 0.0, "format": 1.0}

        no_box = compute_boxed_score("MMR1/MMR1-RL", "The answer is 1000.", r"1\times 10^3 W")
        assert no_box == {"score": 0.0, "acc": 0.0, "format": 0.0}
        assert boxed_format_reward("No box here") == 0.0
        assert boxed_format_reward(r"Final: \boxed{42}") == 1.0


class TestDecimalToleranceAndPrecisionDetection:
    def test_tolerance_constants(self) -> None:
        assert MMR1_DECIMAL_REL_TOL == 0.01
        assert MMR1_DECIMAL_ABS_TOL == 1e-9

    def test_question_specifies_precision_positive(self) -> None:
        cases = (
            "Round computations to 2 decimal places.",
            "Round your answer to the nearest tenth.",
            "ROUND THE AREA TO 3 SIGNIFICANT FIGURES.",
            "Round it to the nearest hundredth.",
            "Round up to the nearest integer.",
            "Round down to the nearest whole number.",
            "Round off the answer.",
            "Give your answer to the nearest tenth.",
            "Find the volume to the nearest hundredth.",
            "Estimate to the nearest thousandth.",
            "Nearest ten-thousandth.",
            "Give the result to the nearest percent.",
            "Find the price to the nearest cent.",
            "Find the angle to the nearest degree.",
            "Find the length to the nearest unit.",
            "Round to the nearest 0.01.",
            "Express the answer to 2 decimal places.",
            "Leave your answer to one decimal place.",
            "State your answer to three decimal places.",
            "Give your answer to 3 significant figures.",
            "Express to four significant digits.",
            "Find x correct to 2 decimal places.",
            "Give the value correct to three significant figures.",
            "Find the circumference. Use pi = 3.14.",
            r"Take \pi = 3.1416 to compute the area.",
            "Assume π ≈ 3.14 when computing.",
            "Let pi as 3.14.",
            "Take pi to be 3.14.",
            r"Use $\pi = 3.14$ to calculate the area.",
        )
        failures: list[str] = []
        for question in cases:
            if question_specifies_precision(question) is not True:
                failures.append(f"question={question!r}: expected True")
        _assert_no_failures(failures, "precision positive detection")

    def test_question_specifies_precision_negative(self) -> None:
        cases = (
            None,
            "",
            "   ",
            "Find the area of the circle shown in the figure.",
            "Find the perimeter of the shaded region.",
            "Find the nearest point to A on the line.",
            "Walk around to the opposite corner of the square.",
            "Find the radius of the round table.",
            "Is it correct to say the triangle is isosceles?",
            "There is a significant difference between A and B.",
            "Calculate the exact circumference in terms of pi.",
        )
        failures: list[str] = []
        for question in cases:
            if question_specifies_precision(question) is not False:
                failures.append(f"question={question!r}: expected False")
        _assert_no_failures(failures, "precision negative detection")

    def test_is_pure_decimal_literal(self) -> None:
        cases = (
            ("22.608", True),
            ("-0.375", True),
            ("+10.51", True),
            (".5", True),
            ("1,841.98", True),
            ("100", False),
            ("1,000", False),
            (r"338\pi", False),
            ("5/4", False),
            (r"\frac{5}{4}", False),
            ("A", False),
            ("yes", False),
            ("20.5%", False),
            ("", False),
        )
        failures: list[str] = []
        for expr, expected in cases:
            got = _is_pure_decimal_literal(expr)
            if got is not expected:
                failures.append(f"expr={expr!r}: got {got!r}, expected {expected!r}")
        _assert_no_failures(failures, "_is_pure_decimal_literal")

    def test_eval_constant_math_float_valid(self) -> None:
        cases = (
            (r"7.2\pi", 7.2 * math.pi),
            (r"10.89\pi", 10.89 * math.pi),
            (r"\frac{541}{1440}", 541.0 / 1440.0),
            (r"\dfrac{541}{1440}", 541.0 / 1440.0),
            (r"\tfrac{1}{2}\pi", 0.5 * math.pi),
            (r"2\sqrt{3}", 2.0 * math.sqrt(3.0)),
            (r"2\sqrt 3", 2.0 * math.sqrt(3.0)),
            ("1,841.98", 1841.98),
            ("3(1+2)", 9.0),
            ("-(1 + 2.5) * 2", -7.0),
            (r"\left(1 + \frac{1}{2}\right)\pi", 1.5 * math.pi),
            ("(-2)^3", -8.0),
            ("-2^2", -4.0),
            (r"2^{-3}", 0.125),
            (r"6 \div 2 + 2 \cdot 3 - 1 \times 4", 5.0),
            (r"-7.2\pi", -7.2 * math.pi),
            (r"\frac{2\sqrt{3} + 1}{2}", (2.0 * math.sqrt(3.0) + 1.0) / 2.0),
        )
        failures: list[str] = []
        for expr, expected in cases:
            val = _eval_constant_math_float(expr)
            if val is None or val != pytest.approx(expected, rel=1e-12, abs=1e-12):
                failures.append(f"expr={expr!r}: got {val!r}, expected {expected!r}")
        _assert_no_failures(failures, "_eval_constant_math_float valid")

    def test_eval_constant_math_float_rejects_invalid(self) -> None:
        cases = (
            "",
            "   ",
            "2x",
            "338a",
            "x + 1",
            "sqrt(-1)",
            r"\sqrt{-1}",
            r"\sqrt(-1)",
            r"\sqrt -1",
            "1/0",
            r"\frac{1}{0}",
            "10^100",
            r"2^{31}",
            r"10^{-31}",
            "(-2)^0.5",
            "(1 + 2",
            "1 + 2)",
            r"\frac{1}{2",
            r"\sqrt{",
            "1 2",
            "1,2",
            "20.5%",
            r"\sin(1)",
            "1+" * 60 + "1",
        )
        failures: list[str] = []
        for expr in cases:
            val = _eval_constant_math_float(expr)
            if val is not None:
                failures.append(f"expr={expr!r}: got {val!r}, expected None")
        _assert_no_failures(failures, "_eval_constant_math_float invalid")

    def test_unspecified_precision_pure_decimal_1pct_passes(self) -> None:
        cases = (
            (r"7.2\pi", "22.608"),
            ("22.62", "22.608"),
            ("22.61", "22.608"),
            (r"10.89\pi", "34.21"),
            ("34.19", "34.21"),
            ("0.376", "0.375694444"),
            ("0.3757", "0.375694444"),
            (r"\frac{541}{1440}", "0.375694444"),
            ("1842", "1841.98"),
            ("1,842", "1,841.98"),
            ("10.5", "10.51"),
            ("1.805 mol", "1.8 mol"),
            ("1.805", "1.8 mol"),
            ("20.6%", "20.5%"),
            ("10.5", "x = 10.51"),
            ("x = 10.5", "x = 10.51"),
        )
        failures: list[str] = []
        for pred, gt in cases:
            s_none = acc_reward(f"\\boxed{{{pred}}}", gt)
            if s_none != 1.0:
                failures.append(f"pred={pred!r}, gt={gt!r} (no question): got {s_none!r}, expected 1.0")
            s_q = acc_reward(
                f"\\boxed{{{pred}}}",
                gt,
                question="Find the value shown in the figure.",
            )
            if s_q != 1.0:
                failures.append(f"pred={pred!r}, gt={gt!r} (unspecified question): got {s_q!r}, expected 1.0")
        _assert_no_failures(failures, "unspecified-precision 1% decimal")

    def test_precision_specified_questions_reject_approx(self) -> None:
        questions = (
            "Round computations to 2 decimal places.",
            "Give your answer to the nearest tenth.",
            "Find the area; use pi = 3.14.",
        )
        pairs = (
            ("22.62", "22.608"),
            (r"7.2\pi", "22.608"),
            ("34.19", "34.21"),
            (r"10.89\pi", "34.21"),
        )
        failures: list[str] = []
        for question in questions:
            for pred, gt in pairs:
                approx_score = acc_reward(f"\\boxed{{{pred}}}", gt, question=question)
                if approx_score != 0.0:
                    failures.append(
                        f"question={question!r}, pred={pred!r}, gt={gt!r}: approx got {approx_score!r}, expected 0.0"
                    )
                # Exact matches still pass even when precision is specified.
                exact_score = acc_reward(f"\\boxed{{{gt}}}", gt, question=question)
                if exact_score != 1.0:
                    failures.append(
                        f"question={question!r}, gt={gt!r}: exact got {exact_score!r}, expected 1.0"
                    )
        _assert_no_failures(failures, "precision-specified rejection")

    def test_decimal_tolerance_negative_controls(self) -> None:
        cases = (
            # Integer GTs never trigger decimal tolerance
            ("100.5", "100"),
            ("101", "100"),
            # Symbolic GTs never trigger decimal tolerance
            ("1061.86", r"338\pi"),
            ("338", r"338\pi"),
            # Fraction GTs are not pure decimal literals
            ("1.251", "5/4"),
            # Percent symmetry required
            ("20.6", "20.5%"),
            ("20.6%", "20.5"),
            # Out-of-tolerance (>1%) decimals
            ("1.9", "1.8 mol"),
            ("0.06", "0.05"),
            ("4.6", "4.5"),
            # Algebraic expressions
            ("2x", "2.0"),
            ("2.0", "2x"),
        )
        failures: list[str] = []
        for pred, gt in cases:
            score = acc_reward(f"\\boxed{{{pred}}}", gt)
            if score != 0.0:
                failures.append(f"pred={pred!r}, gt={gt!r}: acc_reward={score!r}, expected 0.0")
            approx = _decimal_approx_equal(pred, gt)
            if approx is not False:
                failures.append(f"pred={pred!r}, gt={gt!r}: _decimal_approx_equal={approx!r}, expected False")
        _assert_no_failures(failures, "decimal tolerance negative control")

    def test_compute_boxed_score_honors_extra_info_question(self) -> None:
        unspec = compute_boxed_score(
            "MMR1/MMR1-RL",
            r"\boxed{7.2\pi}",
            "22.608",
            extra_info={"question": "Find the circumference of the circle."},
        )
        assert unspec == {"score": 1.0, "acc": 1.0, "format": 1.0}

        spec = compute_boxed_score(
            "MMR1/MMR1-RL",
            r"\boxed{22.62}",
            "22.608",
            extra_info={"question": "Find the circumference. Round computations to 2 decimal places."},
            format_score=0.1,
        )
        assert spec == {"score": pytest.approx(0.1), "acc": 0.0, "format": 1.0}

        spec_pi = compute_boxed_score(
            "MMR1/MMR1-RL",
            r"\boxed{34.19}",
            "34.21",
            extra_info={"question": "Use pi = 3.14 to find the area."},
            format_score=0.1,
        )
        assert spec_pi == {"score": pytest.approx(0.1), "acc": 0.0, "format": 1.0}

        no_extra = compute_boxed_score(
            "MMR1/MMR1-RL",
            r"\boxed{22.62}",
            "22.608",
            extra_info=None,
        )
        assert no_extra == {"score": 1.0, "acc": 1.0, "format": 1.0}
