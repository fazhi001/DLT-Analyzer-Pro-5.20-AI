import json

from dlt_analyzer_pro import ai_settings


def test_new_install_starts_from_uniform_baseline(tmp_path, monkeypatch):
    path = tmp_path / "ai_settings.json"
    monkeypatch.setattr(ai_settings, "settings_path", lambda: path)

    settings = ai_settings.load_ai_settings()

    assert settings["front_model_share"] == 0.0
    assert settings["back_model_share"] == 0.0


def test_legacy_unvalidated_model_share_is_not_reused(tmp_path, monkeypatch):
    path = tmp_path / "ai_settings.json"
    path.write_text(
        json.dumps(
            {
                "front_model_share": 1.0,
                "back_model_share": 1.0,
                "baseline_guard": False,
                "last_dynamic_result": {
                    "front_model_share": 1.0,
                    "back_model_share": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ai_settings, "settings_path", lambda: path)

    settings = ai_settings.load_ai_settings()

    assert settings["front_model_share"] == 0.0
    assert settings["back_model_share"] == 0.0
    assert settings["baseline_guard"] is True


def test_current_independent_guard_result_can_enable_model(tmp_path, monkeypatch):
    path = tmp_path / "ai_settings.json"
    path.write_text(
        json.dumps(
            {
                "front_model_share": 1.0,
                "back_model_share": 1.0,
                "last_dynamic_result": {
                    "evaluation_version": 2,
                    "front_model_share": 0.25,
                    "back_model_share": 0.5,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ai_settings, "settings_path", lambda: path)

    settings = ai_settings.load_ai_settings()

    assert settings["front_model_share"] == 0.25
    assert settings["back_model_share"] == 0.5


def test_corrupt_file_cannot_return_partially_loaded_unsafe_values(
    tmp_path, monkeypatch
):
    path = tmp_path / "ai_settings.json"
    path.write_text(
        json.dumps(
            {
                "weights": {"bayesian": "not-a-number"},
                "front_model_share": 1.0,
                "back_model_share": 1.0,
                "baseline_guard": False,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ai_settings, "settings_path", lambda: path)

    settings = ai_settings.load_ai_settings()

    assert settings["front_model_share"] == 0.0
    assert settings["back_model_share"] == 0.0
    assert settings["baseline_guard"] is True
