import sys
from pathlib import Path

import pytest

from fly_brain.live.launch import GameSession

# Stands in for the LiveControl game test: writes the connection file, waits for the stop file.
FAKE_GAME = """
import json, pathlib, sys, time
run = pathlib.Path(sys.argv[1])
run.mkdir(parents=True, exist_ok=True)
(run / "honey-factory-control.json").write_text(json.dumps({"port": 1, "token": "t"}))
while not (run / "honey-factory-control.stop").exists():
    time.sleep(0.05)
(run / "honey-factory-control.json").unlink()
"""


def test_game_session_waits_for_the_connection_and_stops_the_game(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    command = [sys.executable, "-c", FAKE_GAME, str(run_dir)]

    with GameSession(command, run_dir, start_timeout=20.0, log=tmp_path / "game.log") as session:
        assert session.connection_file == run_dir / "honey-factory-control.json"
        assert session.connection_file.exists()

    assert session.exit_code == 0
    assert not (run_dir / "honey-factory-control.stop").exists()


def test_game_session_reports_a_game_that_dies_before_connecting(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "raise SystemExit(3)"]

    session = GameSession(command, tmp_path / "run", start_timeout=20.0, log=tmp_path / "g.log")
    with pytest.raises(RuntimeError, match="exited"), session:
        pass


def test_game_session_removes_a_stale_connection_file_before_launch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "honey-factory-control.json").write_text("{}")
    command = [sys.executable, "-c", "import time; time.sleep(30)"]

    with (
        pytest.raises(TimeoutError),
        GameSession(command, run_dir, start_timeout=0.5, stop_timeout=1.0, log=tmp_path / "g.log"),
    ):
        pass
