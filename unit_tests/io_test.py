import unittest
import numpy as np
from uitls.io_clouds import save_txt_0
from unit_tests.object_tracking_test import ClusterAccumulatorTest

class IOTestCase(unittest.TestCase):
    def test_something(self):
        self.assertEqual(True, False)  # add assertion here

    def test_save_txt(self):
        accumulator = ClusterAccumulatorTest()

        points = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ])

        accumulator.add_cluster(0, "000360", points)

        points = np.array([
            [0, 0, 2],
            [2, 0, 0],
            [0, 2, 0],
            [0, 3, 0]
        ])

        accumulator.add_cluster(1, "000360", points)

        objects = accumulator.get_objects()

        print(objects)

        parent_dir = "../data/00"
        points, indexes = save_txt_0(accumulator, parent_dir)

        print(points)
        print("scalar field: ", indexes)

        self.assertEqual(True, True)

if __name__ == '__main__':
    unittest.main()
