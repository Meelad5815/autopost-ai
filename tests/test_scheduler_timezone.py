import unittest
from datetime import datetime, timezone

from scheduler import next_slot


class SchedulerTimezoneTests(unittest.TestCase):
    def setUp(self):
        self.slots = [{"time": "10:00"}, {"time": "12:00"}, {"time": "14:00"}, {"time": "16:00"}, {"time": "18:00"}]

    def test_naive_datetime_is_interpreted_in_schedule_timezone(self):
        result, slot = next_slot(datetime(2026, 12, 30, 16, 30), self.slots)
        self.assertEqual(slot["time"], "18:00")
        self.assertEqual(result.isoformat(), "2026-12-30T18:00:00+05:00")

    def test_aware_utc_datetime_is_converted_before_slot_selection(self):
        now = datetime(2026, 12, 30, 13, 30, tzinfo=timezone.utc)  # 18:30 in Karachi
        result, slot = next_slot(now, self.slots, "Asia/Karachi")
        self.assertEqual(slot["time"], "10:00")
        self.assertEqual(result.isoformat(), "2026-12-31T10:00:00+05:00")

    def test_exact_slot_time_moves_to_next_day(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)  # 15:00 in Karachi
        result, slot = next_slot(now, self.slots)
        self.assertEqual(slot["time"], "16:00")
        self.assertEqual(result.isoformat(), "2026-12-30T16:00:00+05:00")

    def test_empty_slots_raise_clear_error(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            next_slot(datetime(2026, 12, 30, 10, 0), [])


if __name__ == "__main__":
    unittest.main()
