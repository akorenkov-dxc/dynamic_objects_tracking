import unittest
from src.object_tracking.objects import ObjectsAccumulator

class ObjectsTestCase(unittest.TestCase):

    def test_class_ClusterAccumulatorTest_1(self):

        accumulator = ObjectsAccumulator()

        accumulator.load_full_state_from_txt("saved_clusters.txt")

        self.assertEqual(True, True )


if __name__ == '__main__':
    unittest.main()
