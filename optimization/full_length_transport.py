"""Paced socket stream with a frame queue and independent byte credit."""
from dataclasses import dataclass
import math
import queue
import socket
import struct
import threading
import time

QUANTUM = 65536
MAX_GROUP = 192 << 20
MAX_IN_FLIGHT = 256 << 20
LENGTH = struct.Struct('!I')
MAX_FRAME = MAX_GROUP - LENGTH.size


@dataclass(frozen=True)
class WallTrace:
    rates: tuple
    slot_seconds: float
    phase_seconds: float

    def __post_init__(self):
        if (not self.rates or any(not math.isfinite(x) or x <= 0 for x in self.rates) or
                not math.isfinite(self.slot_seconds) or self.slot_seconds <= 0 or
                not math.isfinite(self.phase_seconds) or self.phase_seconds < 0):
            raise ValueError('invalid wall-clock bandwidth trace')

    def deadline(self, start, bits):
        # The last rate persists after the final transition.
        for index, rate in enumerate(self.rates, 1):
            end = index * self.slot_seconds - self.phase_seconds
            if end <= start:
                continue
            available = (end - start) * rate * 1e9
            if bits <= available:
                return start + bits / (rate * 1e9)
            bits -= available
            start = end
        return start + bits / (self.rates[-1] * 1e9)


def _quanta(frames, quantum, group_limit):
    """Combine only at quantum boundaries, without concatenating whole groups."""
    group = []
    size = 0
    for frame in frames:
        nbytes = LENGTH.size + len(frame)
        if group and size + nbytes > group_limit:
            yield from _group_quanta(group, quantum)
            group, size = [], 0
        group.extend((memoryview(LENGTH.pack(len(frame))), memoryview(frame)))
        size += nbytes
    if group:
        yield from _group_quanta(group, quantum)


def _group_quanta(group, quantum):
    tail = None
    for view in group:
        if tail is not None:
            take = min(quantum - len(tail), len(view))
            tail.extend(view[:take])
            view = view[take:]
            if len(tail) == quantum:
                yield tail, True
                tail = None
        while len(view) >= quantum:
            yield view[:quantum], False
            view = view[quantum:]
        if view:
            tail = bytearray(view)
    if tail is not None:
        yield tail, True


def transfer(frames, bandwidth, restore, *, origin, merged=False, quantum=QUANTUM,
             max_frame=MAX_FRAME, group_limit=MAX_GROUP, byte_limit=MAX_IN_FLIGHT,
             timeout=600):
    """Transfer length-prefixed frames in one socket byte stream.

    The single receiver slot covers active receive plus queue. The main thread
    holds at most one additional frame during recovery. Byte credit includes
    bytes in the socket, receive buffer and callback until recovery returns.
    """
    if (not frames or any(type(f) is not bytes or not 0 < len(f) <= max_frame for f in frames)
            or not 0 < quantum <= byte_limit):
        raise ValueError('frame exceeds transport limits')
    largest = max(map(len, frames)) + LENGTH.size
    if byte_limit < largest + quantum or (merged and group_limit < largest):
        raise ValueError('frame exceeds transport limits')
    if not isinstance(bandwidth, WallTrace):
        if bandwidth is not None and (not math.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError('invalid bandwidth')
        advance = (lambda start, bits: start) if bandwidth is None else (
            lambda start, bits: start + bits / (bandwidth * 1e9))
    else:
        advance = bandwidth.deadline
    clock = lambda: time.perf_counter() - origin
    deadline = clock() + timeout
    rows = [{} for _ in frames]
    ready = queue.Queue(maxsize=1)
    receive_slot = threading.Semaphore(1)
    stopped = threading.Event()
    credit = threading.Condition()
    held = high = 0
    failures = []
    stats = dict(send_calls=0, staging_bytes=0, sent_bytes=0, received_bytes=0, send_blocking_seconds=0.,
                 credit_wait_seconds=0., pacing_wait_seconds=0.)

    def check():
        if failures:
            raise failures[0]
        if stopped.is_set():
            raise RuntimeError('socket transfer cancelled')
        if clock() >= deadline:
            raise TimeoutError('socket transfer deadline exceeded')

    def guarded(worker):
        try:
            worker()
        except BaseException as exc:
            if not stopped.is_set():
                failures.append(exc)
            stopped.set()
            with credit:
                credit.notify_all()

    def send():
        nonlocal held, high
        due = clock()
        stats['send_start'] = due
        pieces = _quanta(frames, quantum, group_limit if merged else 0)
        for piece, copied in pieces:
            check()
            size = len(piece)
            with credit:
                wait = clock()
                while held + size > byte_limit:
                    check()
                    credit.wait(.02)
                    due = max(due, clock())
                stats['credit_wait_seconds'] += clock() - wait
                held += size
                high = max(high, held)
            # A blocked socket or a delayed sender does not accumulate bandwidth.
            due = advance(max(due, clock()), size * 8)
            before = clock()
            while (remaining := due - clock()) > 0:
                check()
                # Yield during short intervals; Windows can round positive
                # sub-millisecond sleeps up to a system timer tick.
                time.sleep(min(remaining - .002, .01) if remaining > .002 else 0)
            stats['pacing_wait_seconds'] += clock() - before
            before = clock()
            sent = 0
            while sent < size:
                check()
                try:
                    count = sender.send(memoryview(piece)[sent:])
                except socket.timeout:
                    continue
                if not count:
                    raise ConnectionError('socket send returned zero')
                sent += count
                stats['sent_bytes'] += count
                stats['send_calls'] += 1
            stats['send_blocking_seconds'] += clock() - before
            stats['staging_bytes'] = max(stats['staging_bytes'], size if copied else 0)
        stats['send_end'] = clock()

    def read_exact(payload):
        view = memoryview(payload)
        offset = 0
        while offset < len(view):
            check()
            try:
                got = receiver.recv_into(view[offset:offset + quantum])
            except socket.timeout:
                continue
            if not got:
                raise EOFError('incomplete application frame')
            offset += got
            stats['received_bytes'] += got

    def receive():
        prefix = bytearray(LENGTH.size)
        for index, expected in enumerate(frames):
            while not receive_slot.acquire(timeout=.02):
                check()
            check()
            row = rows[index]
            row.update(frame=index, receive_start=clock())
            read_exact(prefix)
            size, = LENGTH.unpack(prefix)
            if not 0 < size <= max_frame or size != len(expected):
                raise ValueError('invalid socket frame length')
            row.update(bytes=size + LENGTH.size, payload_bytes=size)
            payload = bytearray(size)
            read_exact(payload)
            row['receive_end'] = clock()
            ready.put_nowait((index, payload))

    sender, receiver = socket.socketpair()
    workers = [threading.Thread(target=guarded, args=(worker,), daemon=True)
               for worker in (send, receive)]
    try:
        for endpoint in (sender, receiver):
            endpoint.settimeout(.05)
        for worker in workers:
            worker.start()
        for expected in range(len(frames)):
            while True:
                check()
                try:
                    index, payload = ready.get(timeout=.02)
                    break
                except queue.Empty:
                    pass
            if index != expected:
                raise ValueError('frame order changed')
            receive_slot.release()
            row = rows[index]
            row['restore_start'] = clock()
            restore(index, payload)
            row['restore_end'] = clock()
            with credit:
                held -= len(payload) + LENGTH.size
                credit.notify_all()
            del payload
    except Exception as exc:
        exc.transfer_stats = stats
        raise
    finally:
        stopped.set()
        with credit:
            credit.notify_all()
        for endpoint in (sender, receiver):
            try:
                endpoint.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            endpoint.close()
        for worker in workers:
            if worker.ident is not None:
                worker.join(timeout=2)
        if any(w.is_alive() for w in workers):
            raise RuntimeError('socket worker did not exit')
    if failures:
        raise failures[0]
    sizes = sorted(map(len, frames), reverse=True)
    total = sum(sizes) + LENGTH.size * len(frames)
    network = max(row['receive_end'] for row in rows) - stats['send_start']
    return {**stats, 'frames': rows, 'wire_bytes': total, 'queue_capacity': 1,
            'max_frame_bytes': max_frame, 'group_limit_bytes': group_limit if merged else None,
            'byte_limit': byte_limit, 'peak_in_flight_bytes': high,
            'receiver_buffer_bound_bytes': sum(sizes[:2]),
            'network_wall_seconds': network, 'transport_wall_seconds': clock(),
            'actual_goodput_gbps': 8 * total / max(network, 1e-12) / 1e9}
