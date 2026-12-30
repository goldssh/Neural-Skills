import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import install


def test_the_installer_asks_for_the_version_the_requirements_ask_for():
    assert install.TORCH in open(os.path.join(install.ROOT, "requirements.txt")).read().split()


def test_steps():
    w, l = install.steps(True), install.steps(False, models=False)
    assert len(w) == 3 and "cu126" in w[0][-1] and w[2][1].endswith("download_models.py")
    assert len(l) == 1 and l[0][-1].endswith("requirements.txt")


def test_the_plugin_needs_python_alone(tmp_path):
    """No site packages at all (-S -E): the page promises that a plugin needs no installation."""
    text = tmp_path / "manual.txt"
    text.write_text("Manual\n\n" + "\n\n".join(f"Part {i}\n\nThe pump number {i} is checked every {i + 2} days by the crew of hall {i}." for i in range(150)), encoding="utf-8")
    r = subprocess.run([sys.executable, "-S", "-E", "-m", "nskills", "export", str(text), str(tmp_path / "out"), "--hook"], cwd=install.ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "plugin ready" in r.stdout, r.stderr
