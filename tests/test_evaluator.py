import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ats_evaluator
from ats_evaluator import (
    LLMSuggestionError,
    compute_similarity,
    fallback_suggestions,
    find_missing_keywords,
    load_resume,
    normalize_text,
    parse_args,
    parse_sections,
    report_sections,
    suggest_rewrites,
    validate_text,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUME = ROOT / "sample_resume.pdf"


def test_normalize_text_replaces_aliases():
    text = normalize_text("Built ML with NLP")
    assert "machine learning" in text
    assert "natural language processing" in text


def test_sample_resume_reports_missing_docker():
    resume_text = load_resume(SAMPLE_RESUME)
    jd_text = "We need a machine learning engineer with Docker experience."
    missing = find_missing_keywords(resume_text, jd_text)
    assert "docker" in missing


@pytest.mark.parametrize("blank", ["", "   ", "\n\t  "])
def test_empty_or_whitespace_text_raises_value_error(blank):
    with pytest.raises(ValueError):
        validate_text(blank, "Resume text")
    with pytest.raises(ValueError):
        compute_similarity(blank, "Python developer")
    with pytest.raises(ValueError):
        compute_similarity("Python developer", blank)
    with pytest.raises(ValueError):
        find_missing_keywords("Python developer", blank)


def test_alias_k8s_counts_as_kubernetes():
    resume_text = "Deployed services with k8s."
    jd_text = "Experience with Kubernetes is required."
    missing = find_missing_keywords(resume_text, jd_text)
    assert "kubernetes" not in missing


def test_fallback_suggestions_name_section_and_keyword():
    suggestions = fallback_suggestions(["docker"], ["education"])
    assert suggestions == [
        "Add a bullet under EXPERIENCE that shows docker usage.",
        'Add a "EDUCATION" section with a clear header.',
    ]


def test_parse_llm_suggestions_accepts_json_in_code_fence():
    content = '```json\n["Add a bullet under EXPERIENCE that shows Docker usage."]\n```'
    assert ats_evaluator._parse_llm_suggestions(content) == [
        "Add a bullet under EXPERIENCE that shows Docker usage."
    ]


def test_llm_suggestions_need_api_key_in_env(monkeypatch):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    monkeypatch.delenv("ARK_MODEL", raising=False)
    with pytest.raises(LLMSuggestionError):
        ats_evaluator.llm_suggestions("resume", "jd", ["docker"], [])


def test_suggest_rewrites_no_llm_flag_skips_api(monkeypatch):
    def fail_post(*args, **kwargs):
        raise AssertionError("No HTTP call must be made with use_llm=False")

    monkeypatch.setattr(ats_evaluator.requests, "post", fail_post)
    suggestions, source = suggest_rewrites(
        "resume", "jd", ["docker"], [], use_llm=False
    )
    assert source.startswith("offline")
    assert "Add a bullet under EXPERIENCE that shows docker usage." in suggestions


def test_cli_suggest_no_llm_prints_offline_suggestions(capsys):
    exit_code = ats_evaluator.main(
        [str(SAMPLE_RESUME), "--suggest", "--no-llm"]
    )
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Suggestions (offline" in output
    assert "Add a bullet under EXPERIENCE" in output


def test_cli_suggest_without_key_uses_offline_path(monkeypatch, capsys):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    monkeypatch.delenv("ARK_MODEL", raising=False)

    def fail_post(*args, **kwargs):
        raise AssertionError("No HTTP call must be made without a key")

    monkeypatch.setattr(ats_evaluator.requests, "post", fail_post)
    exit_code = ats_evaluator.main([str(SAMPLE_RESUME), "--suggest"])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Suggestions (offline" in output


def test_suggest_rewrites_uses_llm_when_configured(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    monkeypatch.setenv("ARK_MODEL", "test-model")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "choices": [{"message": {"content": '["Add a bullet under EXPERIENCE that shows Docker usage."]'}}]
            }

    monkeypatch.setattr(
        ats_evaluator.requests, "post", lambda *args, **kwargs: FakeResponse()
    )
    suggestions, source = suggest_rewrites("resume", "jd", ["docker"], [])
    assert source == "llm"
    assert suggestions == ["Add a bullet under EXPERIENCE that shows Docker usage."]


def test_cli_parses_suggest_and_no_llm_flags():
    args = parse_args(["resume.pdf", "--suggest", "--no-llm"])
    assert args.suggest is True
    assert args.no_llm is True
    default_args = parse_args(["resume.pdf"])
    assert default_args.suggest is False
    assert default_args.no_llm is False


def test_streamlit_report_has_breakdown_and_chart_data():
    import json

    from streamlit_app import build_report, extract_pdf_bytes

    resume_text = extract_pdf_bytes(SAMPLE_RESUME.read_bytes())
    assert "JANE DOE" in resume_text

    report = build_report(
        resume_text,
        "We need a machine learning engineer with Docker experience.",
        resume_name="sample_resume.pdf",
    )
    assert report["resume"] == "sample_resume.pdf"
    assert "overall" in report
    assert report["sections_present"] == [
        "summary", "skills", "experience", "education"
    ]
    assert report["sections_missing"] == []
    assert "docker" in report["missing_keywords"]
    assert report["missing_keyword_presence"]["docker"] == 0.0
    json.dumps(report)


def test_streamlit_report_rejects_blank_job_description():
    from streamlit_app import build_report

    with pytest.raises(ValueError):
        build_report("Jane Doe\nSKILLS\nPython", "   ")


def test_section_parser_finds_headers_aliases_and_missing_section():
    resume = (
        "Jane Doe\n"
        "Profile\nML engineer.\n"
        "Technical Skills\nPython, Docker\n"
        "Work Experience\nBuilt models.\n"
    )
    sections = parse_sections(resume)
    assert set(sections) == {"summary", "skills", "experience"}
    assert "Docker" in sections["skills"]
    present, missing = report_sections(resume)
    assert present == ["summary", "skills", "experience"]
    assert missing == ["education"]


def test_keyword_in_summary_is_missing_but_in_skills_is_not():
    jd = "We need an engineer with Docker experience."
    base = (
        "Jane Doe\n"
        "SUMMARY\n{docker}"
        "SKILLS\nPython\n"
        "EXPERIENCE\nBuilt models.\n"
        "EDUCATION\nB.S. Computer Science\n"
    )
    docker_only_in_summary = base.format(docker="Docker for deployments.\n")
    assert "docker" in find_missing_keywords(docker_only_in_summary, jd)

    docker_in_skills = base.format(docker="").replace(
        "SKILLS\nPython", "SKILLS\nPython, Docker"
    )
    assert "docker" not in find_missing_keywords(docker_in_skills, jd)
