"""Regression tests for bilingual README reports, figures and interactive HTML outputs."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from resilience_twin.config import PROJECT_ROOT
from resilience_twin.report import build_html_report


def _strip_lang_switch(html_text: str) -> str:
    return re.sub(r'<a class="lang-switch"[^>]*>.*?</a>', "", html_text, flags=re.S)


def test_english_report_is_default_pages_entry_with_zero_cjk_leak():
    p = build_html_report("en")
    assert p == PROJECT_ROOT / "docs" / "index.html"
    txt = p.read_text(encoding="utf-8")
    assert '<html lang="en"' in txt
    assert 'href="./zh/index.html"' in txt
    # Outside the language-switch anchor, not a single CJK character may remain anywhere
    # (prose, table headers, audit labels, JS strings and embedded JSON grid data).
    clean = _strip_lang_switch(txt)
    cjk = re.findall(r"[\u4e00-\u9fff]+", clean)
    assert cjk == [], f"Unexpected Chinese fragments in English report: {cjk[:10]}"
    assert txt.count("data:image/png;base64,") >= 12
    assert 'src="http' not in txt and 'href="https://cdn' not in txt


def test_chinese_report_preserved_at_zh_subpath_and_links_to_english():
    p = build_html_report("zh")
    assert p == PROJECT_ROOT / "docs" / "zh" / "index.html"
    txt = p.read_text(encoding="utf-8")
    assert '<html lang="zh-CN"' in txt
    assert "家庭全生命周期抗风险数字孪生" in txt
    assert 'href="../index.html"' in txt
    assert txt.count("data:image/png;base64,") >= 12


@pytest.mark.skipif(shutil.which("node") is None, reason="node executable not installed")
@pytest.mark.parametrize("lang,expected_marker", [("en", "CNY/mo"), ("zh", "元/月")])
def test_interactive_lab_javascript_syntax_and_dom_render(lang: str, expected_marker: str, tmp_path: Path):
    from resilience_twin.report import build_html_report as _build
    s = _build(lang).read_text(encoding="utf-8")
    js = re.findall(r"<script>(.*?)</script>", s, re.S)[-1]
    harness = """
const ids = {};
function makeEl(val='') {
  return { innerText:'', innerHTML:'', value: val, className:'', style:{}, dataset:{},
    classList:{ toggle(){}, add(){}, remove(){} }, setAttribute(){}, getAttribute(){ return null; } };
}
global.localStorage = { getItem(){ return null; }, setItem(){} };
global.document = {
  documentElement: { getAttribute(){ return 'light'; }, setAttribute(){} },
  getElementById(id){
    if (!(id in ids)) ids[id] = makeEl(id==='lab-arch'?'3':id==='sl-cb'?'6':id==='sl-pp'?'0.2':id==='sl-dt'?'0.45':'');
    return ids[id];
  },
  querySelectorAll(){ return []; }, querySelector(){ return makeEl(); }, createElement(){ return makeEl(); },
  addEventListener(ev, cb){ if (ev==='DOMContentLoaded') global.__domReady = cb; },
  body: { appendChild(){}, removeChild(){} }
};
"""
    tail = "\nglobal.__domReady();\nconsole.log(JSON.stringify({hc: ids['m-hc'].innerText, d: ids['m-d'].innerText}));"
    js_file = tmp_path / f"report_{lang}.js"
    js_file.write_text(harness + "\n" + js + "\n" + tail, encoding="utf-8")
    chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, timeout=20)
    assert chk.returncode == 0, chk.stderr
    run = subprocess.run(["node", str(js_file)], capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    assert expected_marker in run.stdout


def test_english_figures_generated_in_dedicated_subdirectory():
    from resilience_twin.figures import generate_all_figures
    paths = generate_all_figures("en")
    assert len(paths) == 12
    for f in paths:
        assert f.parent.name == "en" and f.parent.parent.name == "figures"
        assert f.exists() and f.stat().st_size > 30_000


def test_cli_language_options_parse():
    from resilience_twin.cli import build_parser
    parser = build_parser()
    assert parser.parse_args(["report", "--lang", "en"]).lang == "en"
    assert parser.parse_args(["report"]).lang == "both"
    assert parser.parse_args(["figures", "--lang", "zh"]).lang == "zh"


def test_readme_language_files_cross_linked():
    en = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (PROJECT_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "README.zh-CN.md" in en
    assert "README.md" in zh
    assert "https://jason-muxin-han.github.io/household-resilience-twin/" in en
