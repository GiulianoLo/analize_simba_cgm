"""simbanator.io.params: the projects' parameter files (G8)."""
import pytest

from simbanator.io import params


def _write(tmp_path, text):
    p = tmp_path / "params.toml"
    p.write_text(text)
    return p


def test_common_then_section_and_none(tmp_path, capsys):
    p = _write(tmp_path, '[common]\nSIM_NAME = "cis25"\nGATE = 0.2\n\n[nb]\nGATE = 0.6\nEND = "None"\n'
                         'LIST = [1, "None", 3]\n')
    k = params.load("x", "nb", path=p)
    assert k == {"SIM_NAME": "cis25", "GATE": 0.6, "END": None, "LIST": [1, None, 3]}
    assert "GATE" in capsys.readouterr().out


def test_unknown_section_is_an_error(tmp_path):
    p = _write(tmp_path, "[a]\nX = 1\n")
    with pytest.raises(KeyError):
        params.load("x", "b", path=p, show=False)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        params.load("x", "a", path=tmp_path / "nope.toml")


def test_params_file_location():
    assert params.params_file("pipeline").parts[-3:] == ("projects", "pipeline", "params.toml")


def test_common_false_reads_the_section_alone(tmp_path):
    p = _write(tmp_path, '[common]\nSIM_NAME = "cis25"\n\n[rt]\nCAMPAIGN = "almac11"\n')
    assert params.load("x", "rt", path=p, show=False, common=False) == {"CAMPAIGN": "almac11"}


def test_marked_blocks_survive_a_rewrite(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "restructure"))
    from nbsplit import upsert_block, write_params
    p = tmp_path / "params.toml"
    write_params(p, {"common": [("A", 1, ["a"])]})
    upsert_block(p, "rt", '[rt]\nCAMPAIGN = "m25_arms"\n')
    upsert_block(p, "rt", '[rt]\nCAMPAIGN = "almac11"\n')          # replaced, not duplicated
    write_params(p, {"common": [("A", 2, [])]})                      # the other builder rewrites its part
    allp = params.read(p)
    assert allp == {"common": {"A": 2}, "rt": {"CAMPAIGN": "almac11"}}
    assert p.read_text().count("[rt]") == 1
