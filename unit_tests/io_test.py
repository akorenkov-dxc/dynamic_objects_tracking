import unittest
import numpy as np
from utils.io_clouds import save_txt_0, log_object
from unit_tests.object_tracking_test import ClusterAccumulatorTest
from src.object_tracking.objects import ObjectsAccumulator
from utils.logger_config import setup_console_logger

logger = setup_console_logger()

def prepare_accumulator(threshold = 1.0):

    points = np.array([
        [0, 0, 0],[0, 1, 0], [1, 0, 0], [1, 1, 0],
        [0, 0, 2], [0, 1, 2], [1, 0, 2], [1, 1, 2],
        [0, 0, 5], [0, 1, 5], [1, 0, 5], [1, 1, 5],
        [0, 0, 10], [0, 1, 10], [1, 0, 10], [1, 1, 10],
        [0, 0, 12], [0, 1, 12], [1, 0, 12], [1, 1, 12],
    ])

    labels = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2,
        3, 3, 3, 3,
        4, 4, 4, 4])

    accumulator = ObjectsAccumulator(threshold)
    accumulator.accumulate(points, labels, "000360")

    accumulator.build_connected_components()

    return accumulator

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

    def create_test_accumulator_1(self):

        accumulator = ClusterAccumulatorTest()

        points = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 2],
            [2, 0, 0],
            [0, 2, 0],
            [0, 3, 0]
        ])

        labels = np.array([0,0,0,1,1,1,1])

        accumulator.accumulate(points, labels, "000360")

        return accumulator

    def test_save_txt(self):

        accumulator = self.create_test_accumulator_1()

        objects = accumulator.get_objects()

        print("objects:", objects)

        # parent_dir = "../data/00"
        # points, indexes = save_txt_0(accumulator, parent_dir)
        #
        # print(points)
        # print("scalar field: ", indexes)

        self.assertEqual(True, True)

    def test_log_object(self):

        accumulator = self.create_test_accumulator()

        objects = accumulator.get_objects()

        print(objects)

        object_id = 4

        log_object(accumulator, object_id)

        self.assertEqual(True, True)

    def test_log_object_1(self):

        accumulator = prepare_accumulator(2.1)

        objects = accumulator.get_objects()

        print(objects)

        object_id = 3

        log_object(accumulator, object_id)

        self.assertEqual(True, True)

if __name__ == '__main__':
    unittest.main()
