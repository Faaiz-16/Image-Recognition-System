"""
Module 9: System Test Suite
-----------------------------
Runs functional, error-handling, and performance tests.

Usage:
    # Terminal 1: python app.py
    # Terminal 2:
    python tests/run_tests.py

Optional:
    python tests/run_tests.py --url http://127.0.0.1:5002
"""

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SAMPLE = os.path.join(BASE_DIR, "static", "uploads", "test_sample.png")
DEFAULT_AIRPLANE = os.path.join(BASE_DIR, "static", "uploads", "airplane.jpg")
INVALID_FILE = os.path.join(BASE_DIR, "static", "uploads", "invalid_test.txt")


def http_get(url):
    with urllib.request.urlopen(url, timeout=15) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def http_post_file(url, file_path):
    filename = os.path.basename(file_path)
    mime_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"

    with open(file_path, "rb") as file_handle:
        file_data = file_handle.read()

    boundary = "----Module9TestBoundary"
    body = (
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def http_post_empty(url):
    request = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=15) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def run_test(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    if detail:
        print(f"       {detail}")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5001", help="Flask base URL")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print("=" * 60)
    print("MODULE 9: SYSTEM TESTS")
    print("=" * 60)
    print(f"Target: {base}\n")

    results = []

    # Functional tests
    try:
        status, data = http_get(f"{base}/health")
        results.append(run_test(
            "Health check returns healthy",
            status == 200 and data.get("status") == "healthy",
            f"status={data.get('status')}",
        ))
    except urllib.error.URLError as error:
        print(f"[FAIL] Cannot connect to server: {error}")
        print("Start server first: python app.py")
        sys.exit(1)

    try:
        with urllib.request.urlopen(f"{base}/", timeout=15) as response:
            html = response.read().decode("utf-8")
        results.append(run_test(
            "Home page loads UI",
            "predictBtn" in html and response.status == 200,
            f"HTTP {response.status}",
        ))
    except urllib.error.URLError as error:
        results.append(run_test("Home page loads UI", False, str(error)))

    if os.path.exists(DEFAULT_SAMPLE):
        status, data = http_post_file(f"{base}/predict", DEFAULT_SAMPLE)
        results.append(run_test(
            "Valid image prediction",
            status == 200 and data.get("status") == "success",
            f"{data.get('predicted_class')} ({data.get('confidence')}%)",
        ))

    if os.path.exists(DEFAULT_AIRPLANE):
        status, data = http_post_file(f"{base}/predict", DEFAULT_AIRPLANE)
        results.append(run_test(
            "Airplane image prediction",
            data.get("predicted_class") == "airplane",
            f"predicted={data.get('predicted_class')}",
        ))

    # Error handling tests
    try:
        status, data = http_post_empty(f"{base}/predict")
        results.append(run_test(
            "Missing file returns error",
            status == 400 and data.get("status") == "error",
            data.get("message"),
        ))
    except urllib.error.HTTPError as error:
        body = json.loads(error.read().decode("utf-8"))
        results.append(run_test(
            "Missing file returns error",
            error.code == 400,
            body.get("message"),
        ))

    if os.path.exists(INVALID_FILE):
        try:
            status, data = http_post_file(f"{base}/predict", INVALID_FILE)
            results.append(run_test(
                "Invalid file type rejected",
                status == 400 and data.get("status") == "error",
                data.get("message"),
            ))
        except urllib.error.HTTPError as error:
            body = json.loads(error.read().decode("utf-8"))
            results.append(run_test(
                "Invalid file type rejected",
                error.code == 400,
                body.get("message"),
            ))

    try:
        http_get(f"{base}/invalid-route-xyz")
        results.append(run_test("404 for unknown route", False))
    except urllib.error.HTTPError as error:
        results.append(run_test("404 for unknown route", error.code == 404))

    # Performance test
    if os.path.exists(DEFAULT_SAMPLE):
        start = time.perf_counter()
        for _ in range(5):
            http_post_file(f"{base}/predict", DEFAULT_SAMPLE)
        elapsed = time.perf_counter() - start
        avg = elapsed / 5
        results.append(run_test(
            "Performance: avg prediction < 2s",
            avg < 2.0,
            f"avg={avg:.3f}s over 5 runs",
        ))

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    print("=" * 60)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
