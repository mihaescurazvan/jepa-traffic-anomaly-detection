import csv

from twins_choice import run_name
from vjepa21_table import METHODS


def test_configurations_are_those_chosen_for_vjepa2():
    with open("results/dota/frozen_dev_chosen.csv") as f:
        chosen = {r["model"]: r["chosen"].removeprefix("vjepa2_") for r in csv.DictReader(f) if r["descriptor"] == "vjepa2"}
    assert METHODS["nearest neighbours"] == ("", chosen["knn"])
    for title, name in (("copy", "copy"), ("average of the context", "average")):
        assert METHODS[title] == ("_controls", chosen["surprise"].replace("surprise", name))


def test_names_of_the_runs():
    assert run_name("vjepa2", 1) == "twins_vjepa2" and run_name("vjepa21", 2) == "twins_vjepa21_step2"
