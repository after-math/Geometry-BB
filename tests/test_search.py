import unittest
import torch
from geometry_bb.demo import Planes
from geometry_bb.search import search


class Counted(Planes):
    def __init__(self):
        super().__init__()
        self.fw = self.vjp = 0

    def backward_call(self, g):
        self.vjp += 1

    def forward(self, x):
        self.fw += 1
        z = super().forward(x)
        if z.requires_grad:
            z.register_hook(self.backward_call)
        return z


class AlwaysCorrect(torch.nn.Module):
    def forward(self, x):
        a = x.flatten(1).sum(1) * 0
        return torch.stack([a + 1, a, a - 1], dim=1)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[[0.2, 0.2]]]], dtype=torch.float32)

    def test_accounting_and_known_optimum(self):
        for budget in [100, 200]:
            with self.subTest(budget=budget):
                model = Counted().eval()
                r = search(model, self.x, 0, budget=budget)
                self.assertEqual((model.fw, model.vjp), (r.forwards, r.vjps))
                self.assertEqual(r.prefix_cost, 39)
                self.assertEqual(r.vjps, 41 if budget == 100 else 91)
                self.assertLessEqual(r.cost, budget)
                self.assertEqual(r.local_class, 2)
                self.assertAlmostEqual(r.l2, 0.2, places=4)
                self.assertEqual(int(Planes()(r.best).argmax()), 2)
                self.assertTrue(all(torch.all((x >= 0) & (x <= 1)) for x in r.history))
                self.assertTrue(
                    all(
                        (a - self.x).norm() > (b - self.x).norm()
                        for a, b in zip(r.history, r.history[1:])
                    )
                )
                point, d = r.verify(Planes().eval().double())
                self.assertIsNotNone(point)
                self.assertAlmostEqual(d, 0.2, places=4)
                # A failed offline check cannot affect the online result.
                self.assertEqual(
                    r.verify(AlwaysCorrect().eval().double()), (None, float("inf"))
                )
                self.assertEqual((model.fw, model.vjp), (r.forwards, r.vjps))

    def test_no_seed_continues_prefix(self):
        for rule in ("source", "distance", "logit"):
            r = search(AlwaysCorrect().eval(), self.x, 0, rule=rule)
            self.assertIsNone(r.best)
            self.assertIsNone(r.local_class)
            self.assertEqual(r.l2, float("inf"))
            self.assertEqual(r.cost, 96)

    def test_invalid_input(self):
        model = Planes().eval()
        for x, y, b in [
            (self.x, 1, 100),
            (self.x.double(), 0, 100),
            (self.x + 1, 0, 100),
            (self.x.repeat(2, 1, 1, 1), 0, 100),
            (self.x, 0, 99),
        ]:
            with self.assertRaises(ValueError):
                search(model, x, y, b)
        with self.assertRaises(ValueError):
            search(model.train(), self.x, 0)

    def test_parameter_gradients_untouched(self):
        class Layer(Planes):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, x):
                return super().forward(x) * self.scale

        model = Layer().eval()
        original = self.x.clone()
        search(model, self.x, 0)
        self.assertIsNone(model.scale.grad)
        self.assertTrue(torch.equal(self.x, original))


if __name__ == "__main__":
    unittest.main()
