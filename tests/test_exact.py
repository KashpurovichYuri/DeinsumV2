"""Check minimum-capacity witnesses and inclusive lifetimes by replay, and the threshold under permission."""

from collections import deque
from itertools import combinations, product
import unittest

from tests import extended

from deinsum import (
    Access, Move, Point, Program, Replay, Statement, Word, each_intermediate_feeds_one_consumer,
    emit_moves_for_grouped_updates, gemm, live_counts, min_capacity_at_compulsory_traffic, mttkrp, replay,
)

# Each x[j,k] is read by y and by q, and no step of q can precede the first creation of zz, which needs y complete.
shared_product = Program(
    {"j": 4, "k": 2},
    [
        Statement(Access("v", "j"), Access("w", "k"), Access("x", "jk"), ""),
        Statement(Access("x", "jk"), Access("c", "jk"), Access("y", ""), "jk"),
        Statement(Access("y", ""), Access("E", "jk"), Access("zz", "jk"), ""),
        Statement(Access("x", "jk"), Access("zz", "jk"), Access("q", ""), "jk"),
    ],
    outputs=("y", "q"),
)


def shared_product_trace(program):
    """Drop each x after y reads it and make it again for q from v and w, which stay resident."""
    cells = [(j, k) for j in range(4) for k in range(2)]
    trace = [Move("load", Word("v", (j,))) for j in range(4)] + [Move("load", Word("w", (k,))) for k in range(2)]
    for j, k in cells:  # The first pass of every x: y consumes it at once.
        trace += [program.point("x", j=j, k=k), Move("load", Word("c", (j, k))), program.point("y", j=j, k=k),
                  Move("drop", Word("x", (j, k))), Move("drop", Word("c", (j, k)))]
    for j, k in cells:  # The second pass: zz is read once and never stored.
        trace += [Move("load", Word("E", (j, k))), program.point("zz", j=j, k=k), Move("drop", Word("E", (j, k))),
                  program.point("x", j=j, k=k), program.point("q", j=j, k=k), Move("drop", Word("zz", (j, k))),
                  Move("drop", Word("x", (j, k)))]
    trace += [Move(action, Word(name, ())) for name in ("y", "q") for action in ("store", "drop")]
    return trace + [Move("drop", Word("v", (j,))) for j in range(4)] + [Move("drop", Word("w", (k,))) for k in range(2)]


# The search below is written for MTTKRP with all extents two. A state is (progress of the four chains, inputs
# loaded, inputs dropped, products resident), each set a bit mask: v[j,l] is input bit 2j+l, w[k,l] 4+2k+l,
# t[i,j,k] 8+4i+2j+k, and x[j,k,l] is product bit 4j+2k+l. Chain 2i+l is u[i,l], whose steps (j,k) follow _SJ, _SK.
_SJ, _SK = (0, 0, 1, 1), (0, 1, 0, 1)


def _v(j, l):
    """Return the bit of v[j,l]."""
    return 1 << (2 * j + l)


def _w(k, l):
    """Return the bit of w[k,l]."""
    return 1 << (4 + 2 * k + l)


def _t(i, j, k):
    """Return the bit of t[i,j,k]."""
    return 1 << (8 + 4 * i + 2 * j + k)


def _x(j, k, l):
    """Return the bit of x[j,k,l]."""
    return 1 << (4 * j + 2 * k + l)


def _owed():
    """Map each progress to the inputs no later step reads and the products a later step still reads."""
    done, pend = {}, {}
    for index in range(625):
        progress = (index % 5, (index // 5) % 5, (index // 25) % 5, index // 125)
        read = 0
        for j, l in product(range(2), repeat=2):
            if progress[l] > 2 * j + 1 and progress[2 + l] > 2 * j + 1:
                read |= _v(j, l)
        for k, l in product(range(2), repeat=2):
            if progress[l] > 2 + k and progress[2 + l] > 2 + k:
                read |= _w(k, l)
        for i, j, k in product(range(2), repeat=3):
            if progress[2 * i] > 2 * j + k and progress[2 * i + 1] > 2 * j + k:
                read |= _t(i, j, k)
        owed = 0
        for j, k, l in product(range(2), repeat=3):
            if progress[l] <= 2 * j + k or progress[2 + l] <= 2 * j + k:
                owed |= _x(j, k, l)
        done[progress], pend[progress] = read, owed
    return done, pend


_DONE, _PEND = _owed()


def _bits(mask):
    """Yield the set bits of a mask, lowest first."""
    while mask:
        low = mask & -mask
        yield low
        mask ^= low


def _input(bit):
    """Name an input bit."""
    n = bit.bit_length() - 1
    if n < 4:
        return Word("v", (n // 2, n % 2))
    if n < 8:
        return Word("w", ((n - 4) // 2, (n - 4) % 2))
    n -= 8
    return Word("t", (n // 4, (n % 4) // 2, n % 2))


def _product(bit):
    """Name a product bit."""
    n = bit.bit_length() - 1
    return Word("x", (n // 4, (n % 4) // 2, n % 2))


def _settle(state):
    """Drop what no later step can need."""
    progress, loaded, dead, resident = state
    return progress, loaded, dead | (loaded & _DONE[progress]), resident & _PEND[progress]


def _stuck(state):
    """Report whether an owed read can no longer be served."""
    progress, loaded, dead, resident = state
    for j, k, l in product(range(2), repeat=3):
        if (_PEND[progress] & _x(j, k, l)) and not (resident & _x(j, k, l)) and ((_v(j, l) | _w(k, l)) & dead):
            return True
    for i, j, k in product(range(2), repeat=3):
        if not (progress[2 * i] > 2 * j + k and progress[2 * i + 1] > 2 * j + k) and (dead & _t(i, j, k)):
            return True
    return False


def _successors(state, capacity):
    """Yield each operation's settled state with the operation and the drops just before it."""
    progress, loaded, dead, resident = state
    if _stuck(state):
        return
    started = sum(1 <= q <= 3 for q in progress)
    plans = []
    for chain in range(4):
        if progress[chain] < 4:
            i, l = divmod(chain, 2)
            j, k = _SJ[progress[chain]], _SK[progress[chain]]
            need = _x(j, k, l)
            more = 0 if resident & need else _v(j, l) | _w(k, l)
            held = loaded | _t(i, j, k) | more
            if (_t(i, j, k) | more) & dead:
                continue
            following = (*progress[:chain], progress[chain] + 1, *progress[chain + 1:])
            base = bin(held & ~dead).count("1") + bin(resident | need).count("1") + started + (progress[chain] == 0)
            plans.append(("update", chain, following, held, resident | need, _t(i, j, k) | more, need, base))
    for j, k, l in product(range(2), repeat=3):
        bit = _x(j, k, l)
        if not (_PEND[progress] & bit) or (resident & bit):
            continue
        need = _v(j, l) | _w(k, l)
        if need & dead:
            continue
        held = loaded | need
        base = bin(held & ~dead).count("1") + bin(resident | bit).count("1") + started
        plans.append(("create", (j, k, l), progress, held, resident | bit, need, 0, base))
    for kind, what, following, held, kept, needed_inputs, needed_products, base in plans:
        pool = [b for b in range(16) if (loaded & ~dead & ~_DONE[progress] & ~needed_inputs) >> b & 1]
        pool += [16 + b for b in range(8) if (resident & ~needed_products) >> b & 1]
        lack = base - capacity
        if lack > len(pool):
            continue
        for drops in combinations(pool, max(lack, 0)):
            dropped_inputs = sum(1 << b for b in drops if b < 16)
            dropped_products = sum(1 << (b - 16) for b in drops if b >= 16)
            yield (_settle((following, held, dead | dropped_inputs, kept & ~dropped_products)),
                   (kind, what), dropped_inputs, dropped_products)


def _trace_of(path):
    """Turn a path into an explicit trace: the drops, the loads, the operation, then what the settled state drops."""
    trace = []
    for state, (kind, what), dropped_inputs, dropped_products, following in path:
        progress, loaded, dead, resident = state
        next_progress, next_loaded, next_dead, next_resident = following
        trace += [Move("drop", _input(b)) for b in _bits(dropped_inputs)]
        trace += [Move("drop", _product(b)) for b in _bits(dropped_products)]
        trace += [Move("load", _input(b)) for b in _bits(next_loaded & ~loaded)]
        if kind == "update":
            i, l = divmod(what, 2)
            j, k = _SJ[progress[what]], _SK[progress[what]]
            read = _x(j, k, l)
            if not resident & read:
                trace.append(Point("x", (j, k, l)))
            trace.append(Point("u", (i, j, k, l)))
            if next_progress[what] == 4:
                trace += [Move("store", Word("u", (i, l))), Move("drop", Word("u", (i, l)))]
        else:
            read = _x(*what)
            trace.append(Point("x", what))
        for b in _bits(next_loaded & ~dead & next_dead & ~dropped_inputs):  # Inputs nothing owes any more.
            trace.append(Move("drop", _input(b)))
        for b in _bits((resident | read) & ~next_resident & ~dropped_products):  # The product read or made.
            trace.append(Move("drop", _product(b)))
    return trace


def tiny_mttkrp_trace_under_permission(capacity):
    """Return a trace of MTTKRP with all extents two at compulsory traffic in ``capacity`` words, or None.

    An exhaustive breadth-first search for that declaration alone, independent of the package. At compulsory traffic
    every input is loaded once and stays resident until the schedule drops it, every output stays from its first
    update to its store, and a product may be made again while its factors are resident. A word is dropped only
    just before an operation that lacks exactly that many words, and a state with an owed read it can no longer
    serve is abandoned. ``None`` means that no such trace exists.
    """
    start = _settle(((0, 0, 0, 0), 0, 0, 0))
    back, frontier = {start: None}, deque([start])
    while frontier:
        state = frontier.popleft()
        if state[0] == (4, 4, 4, 4):
            path = []
            while back[state] is not None:
                previous, (operation, dropped_inputs, dropped_products) = back[state]
                path.append((previous, operation, dropped_inputs, dropped_products, state))
                state = previous
            return _trace_of(path[::-1])
        for following, operation, dropped_inputs, dropped_products in _successors(state, capacity):
            if following not in back:
                back[following] = (state, (operation, dropped_inputs, dropped_products))
                frontier.append(following)
    return None


class ExactThresholdTest(unittest.TestCase):
    program = gemm(2, 2, 2)
    inputs = {"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}

    def test_threshold_order_for_either_operand_layout_replays_at_six_words(self):
        for right, values in [(Access("B", "kj"), self.inputs["B"]), (Access("T", "jk"), [[5, 7], [6, 8]])]:
            with self.subTest(right=right):
                p = gemm(2, 2, 2, right=right)
                data = {"A": self.inputs["A"], right.name: values}
                result = min_capacity_at_compulsory_traffic(p)
                self.assertEqual((result.capacity, result.legal_orders), (6, 2520))
                trace = tuple(emit_moves_for_grouped_updates(p, [result.order]))
                self.assertEqual(replay(p, data, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6, 8))
                with self.assertRaisesRegex(ValueError, "capacity"):
                    replay(p, data, 5, trace)

    def test_hand_order_in_note_has_inclusive_lifetimes(self):
        order = tuple(self.program.points("C"))
        self.assertEqual(live_counts(self.program, order), (3, 5, 6, 6, 6, 6, 5, 3))
        trace = emit_moves_for_grouped_updates(self.program, [order])
        self.assertEqual(replay(self.program, self.inputs, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6, 8))


class ThresholdUnderPermissionTest(unittest.TestCase):
    def test_both_operand_slots_of_one_reader_fit_the_strict_two_word_threshold(self):
        square = Statement(Access("a", ""), Access("a", ""), Access("x", ""), "")
        fourth = Statement(Access("x", ""), Access("x", ""), Access("y", ""), "")
        p = Program({}, (square, fourth), ("y",))
        result = min_capacity_at_compulsory_traffic(p)
        self.assertEqual((result.legal_orders, result.capacity), (1, 2))
        self.assertTrue(each_intermediate_feeds_one_consumer(p))
        trace = tuple(emit_moves_for_grouped_updates(p, [result.order], recomputation=False))
        self.assertIn(Move("drop", Word("x", ())), trace)
        for rule in (False, {}, {"x": False}, True):
            with self.subTest(rule=rule):
                self.assertEqual(replay(p, {"a": 2}, result.capacity, trace, rule), Replay({"y": 16}, 1, 1, 2, 2))

    def test_permission_lowers_the_threshold_when_a_word_feeds_two_consumers(self):
        data = {"v": [2, 3, 5, 7], "w": [11, 13], "c": [[(j + 1) * (k + 2) for k in range(2)] for j in range(4)],
                "E": [[(j + 3) - k for k in range(2)] for j in range(4)]}
        self.assertFalse(each_intermediate_feeds_one_consumer(shared_product))
        strict = min_capacity_at_compulsory_traffic(shared_product)
        self.assertEqual((strict.capacity, shared_product.compulsory), (11, 24))
        trace = shared_product_trace(shared_product)
        for rule in (True, {"x": True}):  # y and q by direct summation; the 32 prescribed updates and eight more.
            run = replay(shared_product, data, 10, trace, rule)
            self.assertEqual(run, Replay({"y": 3111, "q": 5658909}, 22, 2, 10, 40))
        with self.assertRaisesRegex(ValueError, "unsaved live"):  # The same trace needs permission.
            replay(shared_product, data, 12, trace, False)

    @extended
    def test_tiny_mttkrp_threshold_is_eleven_under_the_default_rule_by_exhaustion(self):
        p = mttkrp(2, 2, 2, 2)
        data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
        self.assertFalse(each_intermediate_feeds_one_consumer(p))  # Each x is read once per row: no theorem reaches it.
        self.assertIsNone(tiny_mttkrp_trace_under_permission(10))
        run = replay(p, data, 11, tiny_mttkrp_trace_under_permission(11), True)
        self.assertEqual(run, Replay({"u": [[58, 39], [67, 49]]}, 16, 4, 11, 24))
