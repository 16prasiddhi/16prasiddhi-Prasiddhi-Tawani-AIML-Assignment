import unittest
import pandas as pd
from src.unit1_orderbook import BookEvent, LimitOrderBook, OutOfSequenceError

class OrderBookTests(unittest.TestCase):
    def test_add_and_snapshot(self):
        book = LimitOrderBook()
        t = pd.Timestamp("2026-01-01").to_pydatetime()
        book.apply(BookEvent(t, "X", "BID", "ADD", 99.0, 10, "1"))
        book.apply(BookEvent(t, "X", "ASK", "ADD", 101.0, 8, "2"))
        snap = book.snapshot()
        self.assertEqual(snap["mid_price"], 100.0)
        self.assertAlmostEqual(snap["imbalance"], 2/18)

    def test_out_of_sequence(self):
        book = LimitOrderBook()
        t = pd.Timestamp("2026-01-02").to_pydatetime()
        book.apply(BookEvent(t, "X", "BID", "ADD", 99.0, 1, "1"))
        with self.assertRaises(OutOfSequenceError):
            book.apply(BookEvent(t-pd.Timedelta(seconds=1), "X", "ASK", "ADD", 101.0, 1, "2"))

if __name__ == "__main__":
    unittest.main()
