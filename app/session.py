import asyncio
import time
import uuid
from collections import OrderedDict

from .tools import DataTools

MAX_SESSIONS = 100
SESSION_TTL_S = 2 * 60 * 60
MAX_USER_MESSAGES = 40


class Session:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.tools = DataTools()
        self.messages: list[dict] = []
        self.pending: dict[str, asyncio.Future] = {}
        self.user_turns = 0
        self.busy = False
        self.touched = time.time()

    def request_approval(self, call_id: str) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        self.pending[call_id] = fut
        return fut

    def resolve(self, call_id: str, approved: bool) -> bool:
        fut = self.pending.get(call_id)
        if fut is None or fut.done():
            return False
        fut.set_result(approved)
        return True


class SessionStore:
    """In-memory store with TTL + LRU cap. Swap for Redis if you run multiple workers."""

    def __init__(self) -> None:
        self._s: "OrderedDict[str, Session]" = OrderedDict()

    def create(self) -> Session:
        self._evict()
        s = Session()
        self._s[s.id] = s
        return s

    def get(self, sid: str) -> Session | None:
        s = self._s.get(sid)
        if s:
            s.touched = time.time()
            self._s.move_to_end(sid)
        return s

    def _evict(self) -> None:
        now = time.time()
        for sid in [k for k, v in self._s.items() if now - v.touched > SESSION_TTL_S and not v.busy]:
            del self._s[sid]
        while len(self._s) >= MAX_SESSIONS:
            self._s.popitem(last=False)
