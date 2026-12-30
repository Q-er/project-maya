"""serve/test_fair.py - the FIFO's order and the fair slices (MAYA_FAIR_SLICE_S), against a scripted engine that
continues an answer from wherever the prompt says it got to (as the real engine does with its conversation slots).

    python -m unittest serve.test_fair -v
"""
from __future__ import annotations

import http.client
import json
import os
import random
import string
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (IM_END, PRIORITY_DEFAULT, ByteTokenizer, FairLock, Server, Service,  # noqa: E402
                          make_handler, parse_priority)

ROOT = Path(__file__).resolve().parents[1]


class ResumingEngine:
    """Each conversation's answer is the script whose key its first prompt contains; a later prompt that extends that
    first prompt (prompt + what was already written) gets the rest of the same answer."""

    def __init__(self, tok, answers: dict[str, str], delay_s: float = 0.002):
        self.tok, self.answers, self.delay, self.max_context = tok, answers, delay_s, 32768
        self.end = tok.encode(IM_END, parse_special=True)
        self.bases: list[list[int]] = []
        self.calls: list[tuple[list[int], int]] = []
        self.lock = threading.Lock()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self.lock:
            self.calls.append((list(ids), max_new))
            base = next((b for b in self.bases if ids[:len(b)] == b), None)
            if base is None:
                base = list(ids)
                self.bases.append(base)
        text = self.tok.decode(base)
        answer = next(v for k, v in self.answers.items() if k in text)
        script = self.tok.encode(answer) + self.end
        for t in script[len(ids) - len(base):][:max_new]:
            if cancel.is_set():
                return
            time.sleep(self.delay)
            yield t


class PausingEngine(ResumingEngine):
    """As the real engine: PAUSE ends the request a few tokens later (the ones already on their way still come),
    then its DONE says it was cut ("cancel")."""
    can_pause = True
    LATE = 3

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.paused, self.pauses, self.pause_keeps, self.last = False, 0, [], {}

    def pause(self, keep=False):
        self.paused = True
        self.pauses += 1
        self.pause_keeps.append(bool(keep))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.paused, late, finish = False, None, "stop"
        for t in super().generate(ids, max_new, sampling, cancel, embeddings):
            if self.paused:
                late = self.LATE if late is None else late - 1
                if late == 0:
                    finish = "cancel"
                    break
            yield t
        self.last = {"finish": finish, "generated": 0, "prompt_ms": 0.0, "decode_ms": 0.0}


def collect(svc, user: str, max_new: int, out: dict, cancel=None, stop_after=None, priority=None):
    ids, thinking, max_new = svc.prepare([{"role": "user", "content": user}], None,
                                         {"enable_thinking": False}, max_new)
    sampling = {"_priority": priority} if priority is not None else {}
    text, n = "", 0
    gen = svc.run(ids, thinking, None, max_new, sampling, cancel or threading.Event())
    for kind, val in gen:
        if kind == "event" and val.kind == "content":
            text += val.text
            n += len(val.text)
            if stop_after and n >= stop_after:
                gen.close()                          # the client goes away mid-answer
                break
    out[user] = (text, time.monotonic())


class FairLockOrder(unittest.TestCase):
    def test_waiters_get_it_in_arrival_order(self):
        lock, order = FairLock(), []
        lock.acquire()
        threads = []
        for i in range(6):
            th = threading.Thread(target=lambda i=i: (lock.acquire(), order.append(i), lock.release()))
            th.start()
            threads.append(th)
            while lock.waiting() < i + 1:            # the next one asks only once this one is in line
                time.sleep(0.001)
        lock.release()
        for th in threads:
            th.join(5)
        self.assertEqual(order, list(range(6)))
        self.assertFalse(lock.locked())

    def test_a_timeout_gives_up_its_place(self):
        lock = FairLock()
        lock.acquire()
        self.assertFalse(lock.acquire(timeout=0.05))
        self.assertEqual(lock.waiting(), 0)
        lock.release()
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_a_place_survives_its_wakeups(self):
        lock = FairLock()
        lock.acquire()
        mine = lock.enqueue()
        self.assertFalse(lock.wait_turn(mine, timeout=0.02))
        other = threading.Thread(target=lambda: (lock.acquire(), lock.release()))
        other.start()
        while lock.waiting() < 2:
            time.sleep(0.001)
        lock.release()
        self.assertTrue(lock.wait_turn(mine, timeout=5))   # still first in line, before the later thread
        self.assertEqual(lock.waiting(), 1)
        lock.release()
        other.join(5)


class FairSlices(unittest.TestCase):
    LONG = "".join(random.Random(600).choices(string.ascii_letters, k=600))   # (no loop: the loop guard stays out)
    SHORT = "s" * 20

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ResumingEngine(self.tok, {"long": self.LONG, "short": self.SHORT})
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.env = os.environ.get("MAYA_FAIR_SLICE_S")

    def tearDown(self):
        if self.env is None:
            os.environ.pop("MAYA_FAIR_SLICE_S", None)
        else:
            os.environ["MAYA_FAIR_SLICE_S"] = self.env

    def race(self, **kw):
        out = {}
        a = threading.Thread(target=collect, args=(self.svc, "long one", 4096, out), kwargs=kw)
        a.start()
        while self.svc.latest_request not in self.svc.current_requests:
            time.sleep(0.001)
        b = threading.Thread(target=collect, args=(self.svc, "short one", 4096, out))
        b.start()
        a.join(30)
        b.join(30)
        return out

    def test_off_by_default_the_short_one_waits(self):
        os.environ.pop("MAYA_FAIR_SLICE_S", None)
        out = self.race()
        self.assertEqual(out["long one"][0], self.LONG)
        self.assertEqual(out["short one"][0], self.SHORT)
        self.assertLess(out["long one"][1], out["short one"][1])
        self.assertEqual(len(self.engine.calls), 2)

    def test_the_short_one_goes_first_and_the_long_one_continues(self):
        os.environ["MAYA_FAIR_SLICE_S"] = "0.05"
        out = self.race()
        self.assertEqual(out["short one"][0], self.SHORT)
        self.assertEqual(out["long one"][0], self.LONG)          # nothing lost or repeated at the seam
        self.assertLess(out["short one"][1], out["long one"][1])
        long_calls = [c for c in self.engine.calls if c[0][:len(self.engine.bases[0])] == self.engine.bases[0]]
        self.assertGreaterEqual(len(long_calls), 2)
        first, again = long_calls[0], long_calls[1]
        written = len(again[0]) - len(first[0])
        self.assertGreater(written, 0)
        self.assertEqual(again[1], first[1] - written)          # the budget left, not the whole one again
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])

    def test_pause_keeps_the_tokens_still_on_their_way(self):
        os.environ["MAYA_FAIR_SLICE_S"] = "0.05"
        self.engine = PausingEngine(self.tok, {"long": self.LONG, "short": self.SHORT})
        self.svc.engine = self.engine
        out = self.race()
        self.assertEqual(out["short one"][0], self.SHORT)
        self.assertEqual(out["long one"][0], self.LONG)
        self.assertLess(out["short one"][1], out["long one"][1])
        self.assertGreaterEqual(self.engine.pauses, 1)
        self.assertFalse(self.svc.fifo.locked())

    def test_alone_it_is_never_cut(self):
        os.environ["MAYA_FAIR_SLICE_S"] = "0.01"
        out = {}
        collect(self.svc, "long one", 4096, out)
        self.assertEqual(out["long one"][0], self.LONG)
        self.assertEqual(len(self.engine.calls), 1)

    def test_a_client_gone_while_queued_again_leaves_the_line(self):
        os.environ["MAYA_FAIR_SLICE_S"] = "0.02"
        short = "".join(random.Random(400).choices(string.ascii_lowercase, k=400))
        self.engine.answers["short"] = short                    # long enough to hold the engine for a while
        out = {}
        a = threading.Thread(target=collect, args=(self.svc, "long one", 4096, out),
                             kwargs={"stop_after": 50})
        a.start()
        while self.svc.latest_request not in self.svc.current_requests:
            time.sleep(0.001)
        b = threading.Thread(target=collect, args=(self.svc, "short one", 4096, out))
        b.start()
        a.join(30)
        b.join(30)
        self.assertEqual(out["short one"][0], short)
        self.assertLess(len(out["long one"][0]), len(self.LONG))
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.fifo.waiting(), 0)
        self.assertEqual(self.svc.status["queued"], 0)


class FairLockYields(unittest.TestCase):
    """claim_yield: a runner gives its place up for a waiter once, not every runner at the same time."""

    def full(self, n=4):
        lock = FairLock(n)
        for _ in range(n):
            lock.acquire(units=1)
        return lock

    def test_one_waiter_takes_one_place(self):
        lock = self.full()
        lock.enqueue(units=1)
        self.assertTrue(lock.claim_yield(0.0))
        self.assertFalse(lock.claim_yield(0.0))                 # the others stay: it is covered
        lock.unclaim_yield()                                    # (that runner went on instead)
        self.assertTrue(lock.claim_yield(0.0))

    def test_two_waiters_take_two(self):
        lock = self.full()
        lock.enqueue(units=1)
        lock.enqueue(units=1)
        self.assertEqual([lock.claim_yield(0.0) for _ in range(3)], [True, True, False])

    def test_nobody_waiting_or_a_place_free_nobody_yields(self):
        lock = self.full()
        self.assertFalse(lock.claim_yield(0.0))
        lock.release(units=1)                                   # a place is free: the waiter takes it
        lock.enqueue(units=1)
        self.assertFalse(lock.claim_yield(0.0))

    def test_yielding_frees_the_place_and_ends_the_claim(self):
        lock = self.full()
        first = lock.enqueue(units=1)
        self.assertTrue(lock.claim_yield(0.0))
        again = lock.yield_place(units=1)
        self.assertTrue(lock.wait_turn(first, timeout=1))       # the waiter first, the runner behind it
        self.assertEqual(lock.waiting(), 1)
        self.assertFalse(lock.claim_yield(30.0))                # (a runner put back is no reason yet to cut another)
        self.assertTrue(lock.claim_yield(0.0))                  # (after its own slice it is: long answers take turns)
        lock.leave(again)

    def test_a_request_for_all_places_takes_all(self):
        lock = self.full()
        lock.enqueue(units=None)                                # an image encode, a reload
        self.assertEqual([lock.claim_yield(0.0) for _ in range(5)], [True] * 4 + [False])


class FairSlicesParallel(unittest.TestCase):
    """--parallel: four long answers run, one short request comes - one of them gives its place up, not all four."""
    LONGS = {f"long {c}": "".join(random.Random(700 + i).choices(string.ascii_letters, k=600))
             for i, c in enumerate("ABCD")}
    SHORT = "s" * 20

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ResumingEngine(self.tok, {**self.LONGS, "short": self.SHORT}, delay_s=0.003)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.fifo.set_capacity(4)
        self.env = os.environ.get("MAYA_FAIR_SLICE_S")

    def tearDown(self):
        if self.env is None:
            os.environ.pop("MAYA_FAIR_SLICE_S", None)
        else:
            os.environ["MAYA_FAIR_SLICE_S"] = self.env

    def test_one_short_request_cuts_one_long_answer(self):
        os.environ["MAYA_FAIR_SLICE_S"] = "0.3"
        out, threads = {}, []
        for user in self.LONGS:
            th = threading.Thread(target=collect, args=(self.svc, user, 4096, out))
            th.start()
            threads.append(th)
        while len(self.engine.calls) < 4:
            time.sleep(0.001)
        time.sleep(0.4)                                         # every long answer is past its slice
        short = threading.Thread(target=collect, args=(self.svc, "short one", 4096, out))
        short.start()
        for th in threads + [short]:
            th.join(60)
        self.assertEqual(out["short one"][0], self.SHORT)
        for user, text in self.LONGS.items():
            self.assertEqual(out[user][0], text)                # nothing lost or repeated at the seam
        self.assertTrue(all(out["short one"][1] < out[u][1] for u in self.LONGS))
        resumed = [c for c in self.engine.calls if any(c[0][:len(b)] == b and len(c[0]) > len(b) for b in self.engine.bases)]
        self.assertEqual(len(resumed), 1)
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.fifo._yields, 0)


class PriorityQueueAndPreemption(unittest.TestCase):
    """X-Maya-Priority: higher-priority requests jump the queue and preempt lower-priority runners via PAUSE keep."""
    AFK = "".join(random.Random(801).choices(string.ascii_letters, k=600))
    AFK2 = "".join(random.Random(802).choices(string.ascii_lowercase, k=80))
    FAST = "interactive-ok!"

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = PausingEngine(self.tok, {"afk1": self.AFK, "afk2": self.AFK2, "fast": self.FAST})
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.env_slice = os.environ.get("MAYA_FAIR_SLICE_S")
        self.env_preempt = os.environ.get("MAYA_PRIORITY_PREEMPT")
        os.environ.pop("MAYA_FAIR_SLICE_S", None)
        os.environ.pop("MAYA_PRIORITY_PREEMPT", None)

    def tearDown(self):
        for k, v in (("MAYA_FAIR_SLICE_S", self.env_slice), ("MAYA_PRIORITY_PREEMPT", self.env_preempt)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_parse_priority(self):
        self.assertEqual(parse_priority(None), PRIORITY_DEFAULT)
        self.assertEqual(parse_priority(""), PRIORITY_DEFAULT)
        self.assertEqual(parse_priority(True), PRIORITY_DEFAULT)
        self.assertEqual(parse_priority("bogus"), PRIORITY_DEFAULT)
        self.assertEqual(parse_priority("afk"), 1)
        self.assertEqual(parse_priority("LOW"), 1)
        self.assertEqual(parse_priority("normal"), 5)
        self.assertEqual(parse_priority("interactive"), 10)
        self.assertEqual(parse_priority("urgent"), 20)
        self.assertEqual(parse_priority("10"), 10)
        self.assertEqual(parse_priority(-5), 0)
        self.assertEqual(parse_priority(999), 100)

    def test_priority_order_and_fifo_ties(self):
        lock, order = FairLock(), []
        lock.acquire()
        spec = [("low-1", 1), ("mid-1", 5), ("low-2", 1), ("high-1", 10), ("mid-2", 5), ("high-2", 10)]
        threads = []
        for idx, (label, prio) in enumerate(spec):
            th = threading.Thread(
                target=lambda l=label, p=prio: (lock.acquire(priority=p), order.append(l), lock.release()))
            th.start()
            threads.append(th)
            while lock.waiting() < idx + 1:
                time.sleep(0.001)
        lock.release()
        for th in threads:
            th.join(5)
        self.assertEqual(order, ["high-1", "high-2", "mid-1", "mid-2", "low-1", "low-2"])
        self.assertFalse(lock.locked())

    def test_claim_preempt_strictly_higher_only(self):
        lock = FairLock(2)
        lock.acquire(units=1)
        lock.acquire(units=1)
        lock.enqueue(units=1, priority=1)
        lock.enqueue(units=1, priority=5)
        self.assertFalse(lock.claim_preempt(5))                  # equal/lower never preempts
        self.assertFalse(lock.claim_preempt(10))
        self.assertTrue(lock.claim_preempt(1))                   # priority 5 > 1 needs 1 slot
        self.assertFalse(lock.claim_preempt(1))                  # already covered by pending yield
        lock.unclaim_yield()
        self.assertTrue(lock.claim_preempt(1))

    def test_interactive_preempts_afk_and_resumes_before_queued_afk(self):
        out = {}
        a1 = threading.Thread(target=collect, args=(self.svc, "afk1", 4096, out), kwargs={"priority": 1})
        a1.start()
        while self.svc.latest_request not in self.svc.current_requests:
            time.sleep(0.001)
        a2 = threading.Thread(target=collect, args=(self.svc, "afk2", 4096, out), kwargs={"priority": 1})
        a2.start()
        while self.svc.fifo.waiting() < 1:
            time.sleep(0.001)
        fast = threading.Thread(target=collect, args=(self.svc, "fast", 4096, out), kwargs={"priority": 10})
        fast.start()
        for th in (a1, a2, fast):
            th.join(30)
        self.assertEqual(out["fast"][0], self.FAST)
        self.assertEqual(out["afk1"][0], self.AFK)               # nothing lost or duplicated across PAUSE keep
        self.assertEqual(out["afk2"][0], self.AFK2)
        self.assertLess(out["fast"][1], out["afk1"][1])          # interactive finished before afk1
        self.assertLess(out["afk1"][1], out["afk2"][1])          # preempted afk1 resumed before queued afk2
        self.assertGreaterEqual(self.engine.pauses, 1)
        self.assertTrue(all(self.engine.pause_keeps))            # PAUSE keep pinned state in RAM
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.fifo._yields, 0)

    def test_same_priority_does_not_preempt(self):
        out = {}
        a = threading.Thread(target=collect, args=(self.svc, "afk1", 4096, out), kwargs={"priority": 10})
        a.start()
        while self.svc.latest_request not in self.svc.current_requests:
            time.sleep(0.001)
        b = threading.Thread(target=collect, args=(self.svc, "fast", 4096, out), kwargs={"priority": 10})
        b.start()
        a.join(30)
        b.join(30)
        self.assertLess(out["afk1"][1], out["fast"][1])          # equal priority: no preemption
        self.assertEqual(self.engine.pauses, 0)

    def test_preempt_can_be_disabled_via_env_while_keeping_queue_order(self):
        os.environ["MAYA_PRIORITY_PREEMPT"] = "0"
        out = {}
        a1 = threading.Thread(target=collect, args=(self.svc, "afk1", 4096, out), kwargs={"priority": 1})
        a1.start()
        while self.svc.latest_request not in self.svc.current_requests:
            time.sleep(0.001)
        a2 = threading.Thread(target=collect, args=(self.svc, "afk2", 4096, out), kwargs={"priority": 1})
        a2.start()
        while self.svc.fifo.waiting() < 1:
            time.sleep(0.001)
        fast = threading.Thread(target=collect, args=(self.svc, "fast", 4096, out), kwargs={"priority": 10})
        fast.start()
        for th in (a1, a2, fast):
            th.join(30)
        self.assertEqual(self.engine.pauses, 0)                  # running afk1 was NOT preempted
        self.assertLess(out["afk1"][1], out["fast"][1])          # afk1 finished first
        self.assertLess(out["fast"][1], out["afk2"][1])          # fast still jumped ahead of queued afk2

    def test_http_header_preempts_over_openai_endpoint(self):
        srv = Server(("127.0.0.1", 0), make_handler(self.svc))
        port = srv.server_address[1]
        th_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        th_srv.start()
        out = {}

        def post(prompt: str, prio: str):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            body = json.dumps({
                "model": "test",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            conn.request("POST", "/v1/chat/completions", body=body, headers={
                "Content-Type": "application/json",
                "X-Maya-Priority": prio,
            })
            resp = conn.getresponse()
            data = json.loads(resp.read().decode())
            conn.close()
            out[prompt] = (resp.status, data["choices"][0]["message"]["content"], time.monotonic())

        try:
            t_afk = threading.Thread(target=post, args=("afk1", "afk"))
            t_afk.start()
            while self.svc.latest_request not in self.svc.current_requests:
                time.sleep(0.001)
            t_fast = threading.Thread(target=post, args=("fast", "10"))
            t_fast.start()
            t_afk.join(30)
            t_fast.join(30)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(out["fast"][0], 200)
        self.assertEqual(out["afk1"][0], 200)
        self.assertEqual(out["fast"][1], self.FAST)
        self.assertEqual(out["afk1"][1], self.AFK)
        self.assertLess(out["fast"][2], out["afk1"][2])
        self.assertGreaterEqual(self.engine.pauses, 1)

    def test_progress_silent_while_paused_and_excludes_paused_time(self):
        import contextlib, io
        from serve.server import RequestStat

        now = time.time()
        stat = RequestStat()
        stat.started = now - 15.0
        stat.first_token = now - 14.0
        stat.generated = 50
        stat.max_tokens = 1000
        stat.phase = "thinking"
        stat.holding = False
        stat.paused_s = 13.0

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.svc._progress(now - 5.0, every=1.0, stat=stat)
        self.assertEqual(buf.getvalue(), "")                    # silent while yielded/preempted

        stat.holding = True
        with contextlib.redirect_stdout(buf):
            self.svc._progress(now - 5.0, every=1.0, stat=stat)
        line = buf.getvalue()
        self.assertIn("thinking: 50 of max 1000 tokens", line)
        self.assertIn("50.0 tok/s", line)                       # 50 / (14 - 13) = 50.0 tok/s, not 50 / 14 = 3.6


if __name__ == "__main__":
    unittest.main()
