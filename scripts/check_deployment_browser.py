"""Verify Reader uploads and deterministic UI routes without generative model calls."""

import hashlib
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from check_deployment import MARKER, PUBLIC
from playwright.sync_api import Error, sync_playwright


def sample_pdf():
    import pymupdf

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((45, 55), "Synthetic materials ledger. This document contains only demonstration data.")
        for i in range(4):
            page.draw_line((40, 90 + 30 * i), (400, 90 + 30 * i))
        for j in range(4):
            page.draw_line((40 + 120 * j, 90), (40 + 120 * j, 180))
        for i, row in enumerate([["Material", "2022", "2023"], ["Paper", "35", "48"], ["Glass", "21", "24"]]):
            for j, value in enumerate(row):
                page.insert_text((48 + 120 * j, 110 + 30 * i), value)
        return pdf.tobytes()


def capture(frame, name):
    path = os.getenv("DOCWISE_CAPTURE_DIR")
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)
        frame.page.screenshot(path=str(Path(path) / (name + ".png")))


def check_long_upload(frame):
    """Measure the same public filing as the offline run. Never submit a question."""
    url = ("https://raw.githubusercontent.com/Ulfath16/rag-chatbot-apple-10k/"
           "3b5d010061790a3038026c29a57fc042c436edc3/apple_10k_2024.pdf")
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != "9ef301e18b3485226230c3ef56d6f11cf17d544d7062deb8cfcb1e4085b63b84":
        raise ValueError("Unexpected PDF digest")

    # Keep a browser-side record even when several progress events arrive together.
    frame.evaluate("""() => {
        window.uploadSteps = [];
        window.watchUpload = new MutationObserver(() => {
            const text = document.querySelector('[data-testid="stProgress"]')?.innerText;
            if (text && text !== window.uploadSteps.at(-1)) window.uploadSteps.push(text);
        });
        window.watchUpload.observe(document.body, {subtree:true, childList:true, characterData:true});
    }""")
    started = time.monotonic()
    try:
        frame.locator("input[type=file]").set_input_files(
            {"name": "apple.pdf", "mimeType": "application/pdf", "buffer": data})
        frame.locator(".st-key-mast [data-testid=stCheckbox]").filter(has_text="apple.pdf").first.wait_for(
            state="visible", timeout=200000)
        elapsed = time.monotonic() - started
        frame.locator('.paper img[alt="PDF page 1"]').first.wait_for(state="visible", timeout=15000)
        frame.get_by_text("1 / 97", exact=True).first.wait_for(timeout=8000)
        frame.get_by_text("About Project", exact=True).first.click()
        details = frame.get_by_text("Selected PDF indexed in", exact=False).first.inner_text(timeout=8000)
        if not re.fullmatch(r"Selected PDF indexed in [0-9.]+ s · 97 pages · [1-9]\d* chunks · [1-9]\d* tables", details):
            raise ValueError("Unexpected index statistics")
        print(f"::notice::Apple FY2024 upload to ready {elapsed:.2f} s. {details}")
        capture(frame, "apple-indexed")
        frame.get_by_text("About Project", exact=True).first.click()
    finally:
        steps = frame.evaluate("() => {window.watchUpload.disconnect(); return window.uploadSteps}")
        old_stage = any("analysing visual" in s.lower() for s in steps)
        past = any(re.match(r"(?:[7-9][0-9]|100)%", s) for s in steps)
        print(f"::notice::Observed {len(steps)} upload updates, beyond 62 percent={past}, visual analysis={old_stage}")
        if frame.locator('[class*="st-key-rm_"] button:visible').count():
            frame.locator('[class*="st-key-rm_"] button:visible').first.click(timeout=5000)
            frame.get_by_text("Upload a PDF to start reading.", exact=True).first.wait_for(timeout=10000)
    if old_stage:
        raise ValueError("Unexpected eager analysis")


def exercise(frame):
    # Plain text and seven strokes, below the visual threshold. The first
    # question has no referent and must stop before retrieval or generation.
    stage = "upload"
    try:
        frame.locator("input[type=file]").set_input_files(
            {"name": "materials.pdf", "mimeType": "application/pdf", "buffer": sample_pdf()}
        )
        stage = "indexing"
        frame.locator(".st-key-mast [data-testid=stCheckbox]").first.wait_for(state="attached", timeout=135000)
        box = frame.get_by_placeholder("Ask a question")
        box.fill("What about 2023?", timeout=135000)
        stage = "clarification"
        frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
        frame.locator('.question').first.wait_for(timeout=15000)
        stage = "clarification response"
        frame.get_by_text("Which subject and document should I use?", exact=True).first.wait_for(timeout=25000)
        for action in ("Summary", "Compare", "Tables", "Figures"):
            if not frame.locator(f".st-key-act_{action} button:visible").first.is_enabled():
                print(f"::warning::{action} control is disabled")
                return False
        # Only exercise open-ended table projection on a confirmed offline deployment.
        # If a layout changes, this question could otherwise fall back to generation.
        if "Offline ·" in frame.locator("body").inner_text():
            stage = "structured projection"
            box.fill("Show a table of Paper and Glass for 2023 and 2022")
            frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
            frame.get_by_text("Copied 4 cells from the source.", exact=False).first.wait_for(timeout=25000)
            print("::notice::Reordered two rows by two years through the structured engine")
        stage = "metadata"
        box.fill("List the document names and page counts in a table.")
        frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
        frame.get_by_text("Document properties from the PDF index.", exact=True).first.wait_for(timeout=25000)
        frame.get_by_text("Download complete table", exact=True).first.wait_for(timeout=10000)
        print("::notice::Document metadata and complete table export rendered")
        stage = "citation and source preview"
        source = frame.locator('[class*="st-key-source_"] button:visible').first
        source.wait_for(timeout=15000)
        label = source.inner_text()
        if not all(word in label for word in ("materials.pdf", "p. 1", "S1")):
            return False
        source.click()
        frame.locator(".st-key-plus button:visible").first.click()
        frame.get_by_text("125%", exact=True).first.wait_for(timeout=10000)
        frame.locator(".st-key-minus button:visible").first.click()
        frame.get_by_text("100%", exact=True).first.wait_for(timeout=10000)
        frame.locator('.paper img[alt="PDF page 1"]').first.wait_for(timeout=10000)
        frame.page.mouse.move(1, 1)
        frame.locator(".brand").first.scroll_into_view_if_needed()
        capture(frame, "reader-citation")
        stage = "table extraction"
        frame.locator(".st-key-act_Tables button:visible").first.click()
        frame.get_by_text("Found 1 relevant table(s).", exact=True).first.wait_for(timeout=25000)
        print("::notice::Synthetic PDF indexed, ambiguous question clarified and one table extracted")
        capture(frame, "reader-table")
        stage = "clear and remove"
        frame.locator(".st-key-clear button:visible").first.click()
        frame.locator(".question").first.wait_for(state="hidden", timeout=10000)
        frame.locator('[class*="st-key-rm_"] button:visible').first.click()
        frame.get_by_text("Upload a PDF to start reading.", exact=True).first.wait_for(timeout=10000)
        if frame.locator('[data-testid="stException"]').count():
            return False
        print("::notice::Verified citation, PDF preview, Clear chat and document removal")
        return True
    except Error:
        body = frame.locator("body").inner_text(timeout=3000)
        for label in [
            "Retrieving evidence",
            "sufficient information",
            "Traceback",
            "Processing",
            "processing failed",
            "failed",
            "Select at least one",
            "Request failed",
            "What about 2023?",
            "Which subject",
            "Processing materials.pdf",
            "indexed",
        ]:
            if label in body:
                print(f"::notice::Observed {label}")
        print(f"::warning::Synthetic PDF check failed at {stage}")
        return False
    finally:
        try:
            if frame.locator('[class*="st-key-rm_"] button:visible').count():
                frame.locator('[class*="st-key-rm_"] button:visible').first.click(timeout=5000)
        except Error:
            pass


def verify(page, url):
    host = urlsplit(url).hostname
    status = page.goto(url, wait_until="domcontentloaded", timeout=60000)
    deadline = time.monotonic() + 100
    states = set()
    while time.monotonic() < deadline:
        for frame in page.frames:
            try:
                if urlsplit(frame.url).hostname != host:
                    states.add("other host frame")
                    continue
                body = frame.locator("body").inner_text(timeout=1500)
                if "About Project" in body:
                    states.add("About Project present")
                    capture(frame, "reader-home")
                    if MARKER not in body:
                        frame.get_by_text("About Project", exact=True).first.click(timeout=2500)
                    frame.get_by_text(MARKER, exact=False).first.wait_for(state="visible", timeout=5000)
                    if urlsplit(page.url).hostname == host:
                        about = frame.get_by_text(MARKER, exact=False).first.inner_text()
                        print("::notice::DocWise rendered Grounding revision 8")
                        for flag in ("local-service", "fastapi", "offline mode", "· live ·"):
                            if flag in about:
                                print(f"::notice::Runtime flag {flag}")
                        deployed = re.search(r"Reader commit ([0-9a-f]{40})", frame.locator("body").inner_text())
                        if deployed:
                            print("::notice::Reader commit " + deployed[1])
                            if os.getenv("GITHUB_SHA", deployed[1]) != deployed[1]:
                                print("::warning::Reader checkout differs from test checkout")
                                return False
                        else:
                            print("::warning::Deployment has no visible Git commit")
                        long_check = "--apple" in sys.argv or (
                            os.getenv("GITHUB_ACTIONS") == "true" and host == "docwise-ai-mamta.streamlit.app")
                        if long_check:
                            if not deployed:
                                return False
                            policy = frame.get_by_text("Visual analysis on demand only", exact=True).first
                            try:
                                policy.wait_for(state="visible", timeout=12000)
                            except Error:
                                enabled = frame.get_by_text("Visual analysis enabled during upload", exact=True)
                                if enabled.first.is_visible():
                                    print("::warning::Reader reports eager visual analysis enabled. Upload blocked.")
                                else:
                                    print("::warning::Reader upload policy did not render. Upload blocked.")
                                capture(frame, "reader-upload-policy")
                                return False
                            print("::notice::Verified visual analysis on demand only")
                        frame.get_by_text("About Project", exact=True).first.click()
                        if long_check:
                            try:
                                check_long_upload(frame)
                            except (Error, ValueError, requests.RequestException) as exc:
                                print(f"::warning::Apple report check failed ({type(exc).__name__})")
                                capture(frame, "apple-error")
                                return False
                        frame.locator(".brand").first.scroll_into_view_if_needed()
                        return exercise(frame)
                for label, pattern in [
                    ("sign-in", r"sign in|log in|continue with github"),
                    ("sleeping", r"asleep|wake up|sleeping"),
                    ("access denied", r"access denied|forbidden|permission|blocked"),
                    ("app error", r"traceback|error running app|exception|application error"),
                    ("starting", r"oven|starting up|booting|loading"),
                    ("connection error", r"connection|disconnected|websocket"),
                    ("DocWise", r"DocWise|upload pdfs"),
                    ("Streamlit", r"streamlit"),
                ]:
                    if re.search(pattern, body, re.IGNORECASE):
                        states.add(label)
            except Error:
                states.add("frame changed or unavailable")
        time.sleep(2)
    code = status.status if status else 0
    print(f"::warning::HTTP {code}, frames={len(page.frames)}, states={sorted(states)}")
    return False


if __name__ == "__main__":
    with sync_playwright() as playwright:
        local = "--local" in sys.argv
        if not local and not re.fullmatch(r"https://[a-z0-9-]+\.streamlit\.app", PUBLIC):
            raise SystemExit("Set DOCWISE_PUBLIC_URL to the deployed Reader app first.")
        browser = playwright.chromium.launch(executable_path="/usr/bin/chromium" if local else None)
        try:
            ok = verify(browser.new_page(), "http://127.0.0.1:8513" if local else PUBLIC)
        except Error as exc:
            print(f"::warning::Browser could not open the app ({type(exc).__name__})")
            ok = False
        finally:
            browser.close()
        raise SystemExit(0 if ok else 1)
