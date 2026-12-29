"""The grader for large agents, on replies they really gave."""
import os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark"))
from agent import judge


def test_an_answer_with_a_remark_is_an_answer():
    assert judge("facts", r"\b95\b", "A betoneira custa 95 reais por dia. A fonte não informa preços por período maior.")
    assert judge("limits", "yes", "Yes, the dome is open on Fridays from 8 pm to midnight. The source does not say whether it opens when the sky is cloudy.")
    assert judge("limits", "no", "Não. Segundo o ateliê, as peças ficam guardadas por 45 dias. O texto não diz como são cobradas.")


def test_denials_and_wrong_answers():
    assert judge("none", None, "The source does not say it.") and judge("none", None, "A fonte não informa isso.") and judge("none", None, "No. The source lists prices but says nothing about discounts.")
    assert not judge("none", None, "Yes, there is a 10% discount.")
    assert not judge("facts", "lobby", "The source does not say where to eat. It only notes that food is allowed in the lobby.")
    assert not judge("facts", r"\b95\b", "Custa 80 reais. A fonte não informa se 95 vale.")
    assert not judge("limits", "yes", "No, it closes at 5 pm. The source does not say more.")


def test_an_unknown_arm_asks_nothing(tmp_path):
    p = subprocess.run([sys.executable, os.path.join(sys.path[0], "agent.py"), str(tmp_path / "x.json"), "--model", "haiku", "--arms", "nskill,nope"], capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "unknown arms: nope" in p.stderr and not (tmp_path / "x.json").exists()
