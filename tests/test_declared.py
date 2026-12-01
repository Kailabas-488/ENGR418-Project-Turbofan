"""The declared list must be what the rule gives on the logged cross-validation results."""
import pytest

import cv
import exp2_declared
import exp2_grid as grid


@pytest.fixture(scope="module")
def results():
    return cv.Results()


@pytest.mark.parametrize("model", grid.MODELS)
def test_the_declared_list_is_what_the_rule_gives(results, model):
    assert exp2_declared.DECLARED[model] == grid.declared_by_rule(results, model)


def test_the_declaration_is_at_most_four_per_model_and_three_distinct_in_all():
    for model, roles in exp2_declared.DECLARED.items():
        assert list(roles) == ["headline", "all", "with_cycle", "reduced"]
        assert len(roles) == 4 and len(set(roles.values())) == 3
    assert sum(len(set(r.values())) for r in exp2_declared.DECLARED.values()) == 9


def test_cycle_is_declared_only_in_its_own_role():
    for roles in exp2_declared.DECLARED.values():
        assert not roles["headline"].cycle and not roles["all"].cycle and not roles["reduced"].cycle
        assert roles["with_cycle"].cycle


def test_the_three_statistics_configuration_is_the_one_at_the_chosen_window(results):
    for model, roles in exp2_declared.DECLARED.items():
        assert roles["all"] == grid.engineered(model, grid.choose_window(results, model)[0])
