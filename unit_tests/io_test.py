import unittest
from uitls.io_clouds import save_txt
from unit_tests.object_tracking_test import ClusterAccumulatorTest

class IOTestCase(unittest.TestCase):
    def test_something(self):
        self.assertEqual(True, False)  # add assertion here

    def test_save_txt(self):
        accumulator = ClusterAccumulatorTest()
        accumulator.add_cluster(0)
        accumulator.add_cluster(1)
        accumulator.add_clusters(2, 0)
        accumulator.add_cluster(3)
        accumulator.add_cluster(4)
        accumulator.add_clusters(5, 4)
        accumulator.add_clusters(6, 0)
        accumulator.add_clusters(7, 4)
        accumulator.add_clusters(8, 1)
        accumulator.add_clusters(9, 4)

        objects = accumulator.get_objects()

        print(objects)

        points, indexes = save_txt(accumulator)

        print(points)
        print(indexes)

        self.assertEqual(True, True)

if __name__ == '__main__':
    unittest.main()
