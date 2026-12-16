from mobility_sim.llm_backend import extract_json


def test_extract_json_strips_fences_and_chatter():
    raw = 'Sure! Here it is:\n```json\n{"allocations": [], "rationale": "x"}\n```\nHope it helps.'
    assert extract_json(raw) == '{"allocations": [], "rationale": "x"}'


def test_extract_json_plain_and_braces_only():
    assert extract_json('{"a": 1}') == '{"a": 1}'
    assert extract_json('blah {"a": {"b": 2}} blah') == '{"a": {"b": 2}}'
    assert extract_json("no json here") == "no json here"


def test_rate_limiter_and_retry_hint():
    import time
    from mobility_sim.llm_backend import RateLimiter, suggested_wait_s
    rl = RateLimiter(rpm=2, window_s=0.5)
    t0 = time.monotonic()
    for _ in range(3):
        rl.wait()
    assert time.monotonic() - t0 >= 0.4  # third call had to wait for the window
    assert suggested_wait_s(Exception("Quota exceeded... Please retry in 30.73s.")) == 30.73
    assert suggested_wait_s(Exception("503 busy")) is None
