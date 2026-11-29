import itertools
import random
import unittest

import model_v04 as m


def brute_force_posterior(inst, chosen):
    """Independent check: enumerate causes and every component state explicitly."""
    K, n = len(inst.causes), inst.n
    p_pass = p_pass_ok = 0.0
    for z in range(1 << K):
        pz = 1.0
        for k, (pk, _) in enumerate(inst.causes):
            pz *= pk if (z >> k) & 1 else 1 - pk
        for state in itertools.product((0, 1), repeat=n):      # 1 = failed
            pc = 1.0
            for c in range(n):
                hit = any((z >> k) & 1 and c in inst.causes[k][1] for k in range(K))
                q = 1.0 if hit else inst.p_local[c]
                pc *= q if state[c] else 1 - q
            lik = 1.0
            for c, it in chosen.items():
                lik *= (1 - it.sens) if state[c] else (1 - it.fa)   # test passes
            p_pass += pz * pc * lik
            if not any(state):
                p_pass_ok += pz * pc * lik
    return p_pass_ok / p_pass


class V04Tests(unittest.TestCase):
    def test_closed_form_matches_bruteforce(self):
        for seed in range(5):
            inst = m.generate(seed, 4, E=2)
            rng = random.Random(seed)
            chosen = {c: rng.choice(inst.items[c]) for c in range(4) if rng.random() < 0.7}
            self.assertAlmostEqual(inst.static.posterior_of(chosen),
                                   brute_force_posterior(inst, chosen), places=12)

    def test_incremental_equals_scratch(self):
        inst = m.generate(1, 12)
        b = m.Belief(inst)
        chosen = {}
        for c in (3, 0, 7, 11, 5):
            it = inst.items[c][c % inst.epochs]
            predicted = b.peek(c, it)
            b.apply(c, it)
            chosen[c] = it
            self.assertAlmostEqual(predicted, b.post(), places=12)
            self.assertAlmostEqual(b.post(), inst.static.posterior_of(chosen), places=12)

    def test_more_passing_evidence_raises_posterior(self):
        inst = m.generate(2, 10)
        chosen, last = {}, inst.static.posterior_of({})
        for c in range(10):
            chosen[c] = inst.items[c][0]
            now = inst.static.posterior_of(chosen)
            self.assertGreater(now, last)
            last = now

    def test_budget_respected_in_all_modes(self):
        inst = m.generate(3, 30)
        budget = 0.7 * inst.min_cover_cost
        for mode in ("naive", "hard", "soft"):
            ch = m.greedy(inst, budget, mode, pI=0.05)
            self.assertLessEqual(sum(it.cost for it in ch.values()), budget + 1e-9)
        ch = m.global_epoch(inst, budget)
        self.assertLessEqual(sum(it.cost for it in ch.values()), budget + 1e-9)

    def test_hard_never_violates(self):
        for seed in range(8):
            inst = m.generate(seed, 40)
            ch = m.greedy(inst, 1.2 * inst.min_cover_cost, "hard")
            self.assertEqual(m.violations(inst, ch), 0)

    def test_hard_select_not_worse_than_global_epoch_and_feasible(self):
        for seed in range(8):
            inst = m.generate(seed, 40)
            b = 1.2 * inst.min_cover_cost
            h = m.hard_select(inst, b)
            g = m.global_epoch(inst, b)
            self.assertEqual(m.violations(inst, h), 0)
            self.assertGreaterEqual(inst.static.posterior_of(h) + 1e-12,
                                    inst.static.posterior_of(g))
            self.assertLessEqual(sum(it.cost for it in h.values()), b + 1e-9)

    def test_soft_select_respects_budget_and_beats_naive_when_pI_high(self):
        inst = m.generate(7, 40)
        b = 1.2 * inst.min_cover_cost
        s = m.soft_select(inst, b, 0.1)
        self.assertLessEqual(sum(it.cost for it in s.values()), b + 1e-9)
        n = m.greedy(inst, b, "naive")
        self.assertGreater(m.evaluate(inst, s, 0.1, True)["true_post"],
                           m.evaluate(inst, n, 0.1, False)["true_post"])

    def test_global_epoch_has_no_violations_and_single_epoch(self):
        for seed in range(5):
            inst = m.generate(seed, 40)
            ch = m.global_epoch(inst, 1.2 * inst.min_cover_cost)
            self.assertEqual(m.violations(inst, ch), 0)
            self.assertEqual(len({it.epoch for it in ch.values()}), 1)

    def test_naive_can_violate(self):
        inst = m.generate(0, 60)
        ch = m.greedy(inst, 1.5 * inst.min_cover_cost, "naive")
        self.assertGreater(m.violations(inst, ch), 0)

    def test_oracle_not_worse_than_hard_greedy(self):
        for seed in range(6):
            inst = m.generate(500 + seed, 7, E=3)
            budget = 0.8 * inst.min_cover_cost
            g = inst.static.posterior_of(m.hard_select(inst, budget))
            ch, o = m.oracle_hard(inst, budget)
            self.assertGreaterEqual(o + 1e-12, g)
            self.assertEqual(m.violations(inst, ch), 0)
            self.assertLessEqual(sum(it.cost for it in ch.values()), budget + 1e-9)

    def test_true_equals_model_when_no_integration_failures(self):
        inst = m.generate(4, 30)
        ch = m.greedy(inst, 1.5 * inst.min_cover_cost, "naive")
        r = m.evaluate(inst, ch, 0.0, False)
        self.assertAlmostEqual(r["true_post"], r["own_belief"], places=12)

    def test_true_post_discounts_violations(self):
        inst = m.generate(0, 60)
        ch = m.greedy(inst, 1.5 * inst.min_cover_cost, "naive")
        r = m.evaluate(inst, ch, 0.03, False)
        self.assertLess(r["true_post"], r["own_belief"])

    def test_soft_equals_naive_when_pI_zero(self):
        inst = m.generate(5, 30)
        b = 1.2 * inst.min_cover_cost
        self.assertEqual({c: it.id for c, it in m.greedy(inst, b, "soft", pI=0.0).items()},
                         {c: it.id for c, it in m.greedy(inst, b, "naive").items()})

    def test_cycle_and_missing_dependency_rejected(self):
        with self.assertRaises(ValueError):
            m.check_dag([(1,), (0,)])
        with self.assertRaises(ValueError):
            m.check_dag([(), (5,)])
        with self.assertRaises(ValueError):
            m.check_dag([(0,)])
        order = m.check_dag([(), (0,), (0, 1)])
        self.assertEqual(order, [0, 1, 2])

    def test_constraints_are_pairwise_not_global(self):
        # Two components with no constraint between them may use different epochs.
        inst = m.generate(6, 30)
        free = [(a, b) for a in range(30) for b in range(a + 1, 30) if (a, b) not in inst.skew]
        self.assertTrue(free)
        a, b = free[0]
        ch = {a: inst.items[a][0], b: inst.items[b][3]}
        self.assertEqual(m.violations(inst, ch), 0)


if __name__ == "__main__":
    unittest.main()
