import unittest
import numpy as np
from utils.io_clouds import save_txt_0, log_object
from unit_tests.object_tracking_test import ClusterAccumulatorTest

class IOTestCase(unittest.TestCase):

    def create_test_accumulator(self):

        accumulator = ClusterAccumulatorTest()

        points = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ])

        accumulator.add_cluster("000360", points)

        points = np.array([
            [0, 0, 2],
            [2, 0, 0],
            [0, 2, 0],
            [0, 3, 0]
        ])

        accumulator.add_cluster("000360", points)

        return accumulator

    def test_save_txt(self):

        accumulator = self.create_test_accumulator()

        objects = accumulator.get_objects()

        print(objects)

        parent_dir = "../data/00"
        points, indexes = save_txt_0(accumulator, parent_dir)

        print(points)
        print("scalar field: ", indexes)

        self.assertEqual(True, True)

    def test_log_object(self):

        accumulator = self.create_test_accumulator()

        objects = accumulator.get_objects()

        print(objects)

        object_id = 1

        log_object(accumulator, object_id)

        self.assertEqual(True, True)

if __name__ == '__main__':
    unittest.main()
