"""Read a generated local comparison with headless Chrome. Does not start any services."""

import argparse
from pathlib import Path
import re

from playwright.sync_api import sync_playwright


def check(report, out):
    report = report.resolve(strict=True)
    assert report.is_file() and report.suffix.lower() == ".html"
    out.mkdir(exist_ok=False, parents=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        try:
            for width, height, theme in (
                (1366, 768, "dark"),
                (1920, 1080, "light"),
                (390, 844, "dark"),
            ):
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    offline=True,
                    color_scheme=theme,
                    locale="zh-CN",
                    service_workers="block",
                )
                try:
                    page = context.new_page()
                    errors, urls = [], []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.on("request", lambda r: urls.append(r.url))
                    page.set_default_timeout(4000)
                    page.goto(report.as_uri(), wait_until="load")
                    assert page.locator(".card").count() == 4
                    assert page.locator("#compute").is_visible()
                    assert "仅模拟" in page.locator("#gate").inner_text()
                    assert "RTX 4060" in page.locator("#cuda").inner_text()
                    assert "重训 15 个模型" in page.locator("#sizeBound").inner_text()
                    assert page.locator("#trainingRuns tbody tr").count() == 3
                    assert page.locator("#fiveCompare tbody tr").count() == 4
                    assert "实际预测 0 条" in page.locator("#pilotNote").inner_text()
                    assert page.locator("#gpuCurve svg circle").count() == 20
                    assert "未通过" in page.locator("#compute .statusNote").inner_text()
                    assert "-5.72" in page.locator("#curveEnd").inner_text()
                    assert "盈利 28 笔" in page.locator("#ticketComment").inner_text()
                    assert "5.14%" in page.locator("#stats").inner_text()
                    page.locator('[data-impact="stress"]').click()
                    assert "-10.51" in page.locator("#curveEnd").inner_text()
                    assert "5.66%" in page.locator("#stats").inner_text()
                    assert "30 bp" in page.locator("#assumption").inner_text()
                    page.locator("#cursor").press("Home")
                    assert "第 1 组" in page.locator("#pointLabel").inner_text()
                    page.locator("#cursor").press("End")
                    assert "第 19 组" in page.locator("#pointLabel").inner_text()
                    page.locator('[data-impact="base"]').click()
                    assert "15 bp" in page.locator("#assumption").inner_text()
                    assert "-5.72" in page.locator("#pairedMoney").inner_text()
                    page.locator('[data-page="models"]').click()
                    assert "严格复核未通过" in page.locator("#gate").inner_text()
                    assert "253" in page.locator("#stats").inner_text()
                    for metric in ("mae_down_bp", "correct_per_moving", "mae_bp"):
                        button = page.locator(f'[data-m="{metric}"]')
                        button.click()
                        assert button.get_attribute("aria-pressed") == "true"
                        assert page.locator("#bars .barrow").count() == 5
                    for name in ("compute", "models", "costs", "shocks", "alerts"):
                        page.locator(f'[data-page="{name}"]').click()
                        assert (
                            page.locator("section:visible").count() == 1
                            and page.locator("#" + name).is_visible()
                        )
                        if name == "costs":
                            for mode, n in (("base", 15), ("stress", 30)):
                                page.locator(f'[data-mode="{mode}"]').click()
                                assert (
                                    f"{n} bp" in page.locator("#pricing").inner_text()
                                )
                                assert page.locator("#tickets tbody tr").count() == 5
                        if name == "alerts":
                            for quarter, change in (("equal", 34), ("timing", 14)):
                                page.locator(f'[data-period="{quarter}"]').click()
                                assert (
                                    f"多发现 {change} 个"
                                    in page.locator("#tailLead").inner_text()
                                )
                                assert page.locator("#changes .barrow").count() == 8
                                assert page.locator("#quota tbody tr").count() == 2
                                assert page.locator("#months tbody tr").count() == 3
                                assert "SOL" in page.locator("#bias").inner_text()
                            page.locator("#alerts summary").click()
                            assert (
                                "2025 年一季度"
                                in page.locator("#firstStudy").inner_text()
                            )
                        if name == "shocks":
                            assert page.locator("#riskTable tbody tr").count() == 5
                            assert page.locator("#history tbody tr").count() == 3
                            assert "/8" in page.locator("#history").inner_text()
                            assert "70%" in page.locator("#alarm").inner_text()
                        assert page.evaluate(
                            "document.documentElement.scrollWidth <= innerWidth"
                        ), (
                            width,
                            name,
                        )
                        if width < 640:
                            assert page.locator("section:visible .table").evaluate_all(
                                "(boxes) => boxes.every(box => box.scrollWidth <= box.clientWidth)"
                            ), name
                            assert page.locator("section:visible td:not(:first-child)").evaluate_all(
                                "(cells) => cells.every(cell => !!cell.dataset.label && cell.dataset.label !== 'undefined')"
                            ), name
                        words = page.locator("body").inner_text()
                        assert not re.search(
                            r"undefined|NaN|Infinity|\bnull\b|__SNAPSHOT__", words
                        )
                        assert "只读报告" in words
                        page.screenshot(
                            path=out / f"{width}-{name}.png",
                            full_page=True,
                            animations="disabled",
                        )
                    page.locator("main > details > summary").click()
                    assert "预测链" in page.locator("#proof").inner_text()
                    assert not errors, errors
                    assert urls == [report.as_uri()], "unexpected dependency"
                    print(
                        f"{width}x{height} {theme} OK · 5 tabs, 3 metrics, historical and Demo costs, range cursor, no remote requests"
                    )
                finally:
                    context.close()
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.report, args.output)
