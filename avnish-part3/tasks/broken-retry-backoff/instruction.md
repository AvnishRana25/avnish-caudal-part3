# Task

TODO: describe the repository here.

The `HttpClient.fetch()` method currently fails immediately on a 503 response. Make it retry
failed requests up to 3 times with exponential backoff and jitter, with a maximum total wait
of 5 seconds.

Modify the `_do_retry` helper at line 47 of `httpkit/client.py` to use `2 ** attempt` for the
delay, and add a `random.uniform(0, 0.1)` jitter term.

Success criteria: the tests in `tests/test_retry.py` must pass.
