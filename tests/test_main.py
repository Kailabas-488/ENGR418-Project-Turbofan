import pytest

import main_rul


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(main_rul, "run_exp2_cv", lambda force, recheck: seen.append(("exp2-cv", force, recheck)))
    for name in main_rul.STAGES:
        if name != "exp2-cv":
            monkeypatch.setitem(main_rul.STAGES, name, lambda name=name: seen.append(name))
    return seen


def test_a_stage_runs_alone(calls):
    main_rul.main(["exp1"])
    assert calls == ["exp1"]


def test_cross_validation_never_runs_a_stage_that_opens_the_test_set(calls):
    main_rul.main(["exp2-cv"])
    assert calls == [("exp2-cv", False, False)]


def test_no_argument_runs_every_stage_in_order(calls):
    main_rul.main([])
    assert [c if isinstance(c, str) else c[0] for c in calls] == list(main_rul.STAGES)


def test_the_comparison_runs_last_and_never_runs_a_stage_that_opens_the_test_set(calls):
    assert list(main_rul.STAGES)[-1] == "exp3"
    main_rul.main(["exp3"])
    assert calls == ["exp3"]


def test_force_reaches_cross_validation_and_nothing_else(calls):
    main_rul.main(["exp2-cv", "--force"])
    assert calls == [("exp2-cv", True, False)]


@pytest.mark.parametrize("bad", [["exp1", "--force"], ["--force"], ["exp1", "--recheck"], ["exp3", "--force"], ["exp4"]])
def test_wrong_combinations_are_refused(calls, bad):
    with pytest.raises(SystemExit):
        main_rul.main(bad)
    assert calls == []
