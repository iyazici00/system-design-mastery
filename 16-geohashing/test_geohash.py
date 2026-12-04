"""Tests for geohash.py."""

from __future__ import annotations

import random
import unittest

from geohash import GeoIndex, bounds, encode, haversine_km, neighbours


class EncodeTest(unittest.TestCase):
    def test_matches_the_reference_example(self) -> None:
        # The widely used reference value for (57.64911, 10.40744).
        self.assertEqual(encode(57.64911, 10.40744, 11), "u4pruydqqvj")

    def test_a_longer_hash_extends_the_shorter_one(self) -> None:
        self.assertTrue(encode(51.5, -0.12, 8).startswith(encode(51.5, -0.12, 4)))

    def test_the_point_lies_inside_its_cell(self) -> None:
        rng = random.Random(1)
        for _ in range(500):
            lat, lon = rng.uniform(-89, 89), rng.uniform(-179, 179)
            lat_min, lat_max, lon_min, lon_max = bounds(encode(lat, lon, 7))
            self.assertTrue(lat_min <= lat <= lat_max and lon_min <= lon <= lon_max)

    def test_invalid_input_raises(self) -> None:
        for args in ((91, 0, 5), (0, 181, 5), (0, 0, 0)):
            with self.assertRaises(ValueError):
                encode(*args)


class NeighboursTest(unittest.TestCase):
    def test_eight_distinct_neighbours_of_the_same_length(self) -> None:
        cells = neighbours("gcpvj0")
        self.assertEqual(len(set(cells)), 8)
        self.assertTrue(all(len(c) == 6 and c != "gcpvj0" for c in cells))

    def test_neighbours_cross_the_greenwich_meridian(self) -> None:
        west = encode(51.4779, -0.0005, 6)
        east = encode(51.4779, 0.0005, 6)
        self.assertIn(east, neighbours(west))

    def test_neighbours_wrap_at_the_date_line(self) -> None:
        east_edge = encode(0.0, 179.99, 4)
        self.assertIn(encode(0.0, -179.99, 4), neighbours(east_edge))


class DistanceTest(unittest.TestCase):
    def test_one_degree_of_latitude_is_about_111_km(self) -> None:
        self.assertAlmostEqual(haversine_km(0, 0, 1, 0), 111.19, delta=0.05)

    def test_distance_to_self_is_zero(self) -> None:
        self.assertEqual(haversine_km(51.5, -0.1, 51.5, -0.1), 0.0)


class GeoIndexTest(unittest.TestCase):
    def test_nine_cell_search_matches_brute_force(self) -> None:
        rng = random.Random(2)
        index, points = GeoIndex(6), []
        for n in range(3000):
            lat, lon = 48.85 + rng.uniform(-0.05, 0.05), 2.35 + rng.uniform(-0.07, 0.07)
            points.append((str(n), lat, lon))
            index.add(str(n), lat, lon)
        for _ in range(30):
            lat, lon = 48.85 + rng.uniform(-0.04, 0.04), 2.35 + rng.uniform(-0.06, 0.06)
            exact = {n for n, p_lat, p_lon in points if haversine_km(lat, lon, p_lat, p_lon) <= 0.5}
            self.assertEqual(index.nearby(lat, lon, 0.5), exact)
            self.assertLess(index.examined, len(points))

    def test_own_cell_only_misses_a_point_just_across_the_edge(self) -> None:
        index = GeoIndex(6)
        index.add("east", 51.4779, 0.0005)
        self.assertEqual(index.nearby(51.4779, -0.0005, 0.2), {"east"})
        self.assertEqual(index.nearby(51.4779, -0.0005, 0.2, include_neighbours=False), set())

    def test_invalid_precision_is_rejected_at_creation(self) -> None:
        for bad_precision in (0, -2):
            with self.assertRaises(ValueError):
                GeoIndex(bad_precision)


if __name__ == "__main__":
    unittest.main()
