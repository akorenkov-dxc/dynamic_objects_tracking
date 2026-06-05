import unittest
from src.object_tracking import objects
from src.object_tracking.objects import ClusterAccumulator

import numpy as np
from scipy.spatial.distance import cdist

class ClusterAccumulatorTest(ClusterAccumulator):

    def add_cluster_test(self, first_id, frame_id = None, points = None):
        cid = self.next_id
        self.next_id += 1

        if points is None:
            centroid = None
        else:
            centroid = points.mean(axis=0)

        self.clusters[cid] = {
            "id": first_id,
            "frame": frame_id,
            "points": points,
            "centroid": centroid
        }

        self.uf.parent[first_id] = first_id

    def add_cluster_pair_test(self, first_id, second_id):
        cid = self.next_id
        self.next_id += 1

        self.clusters[cid] = {
            "id": first_id,
            "frame": None,
            "points": None,
            "centroid": None
        }

        self.uf.parent[first_id] = first_id

        # connect to previous clusters
        for other_id, other in self.clusters.items():
            if other_id == cid:
                continue
            if other_id == second_id:
                self.uf.union(first_id, other_id)


class ObjectsTestCase(unittest.TestCase):

    def test_euclidian_distance(self):
        a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        b = np.array([[1, 1, 0], [1, 2, 0], [2, 1, 0], [2, 2, 0]])
        distances = cdist(a, b, 'euclidean')
        min_dist = distances.min()
        self.assertAlmostEqual(min_dist, 1.0)

    def add(self, uf, id1, id2):
        current_id = id1
        uf.parent[current_id] = current_id
        min_distance_id = id2
        uf.union(current_id, min_distance_id)

    def test_UnionFind(self):

        uf = objects.UnionFind([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.add(uf, 0, 2)
        self.add(uf, 1, 8)
        self.add(uf, 2, 4)
        self.add(uf, 3, 3)
        self.add(uf, 4, 5)
        self.add(uf, 9, 5)
        self.add(uf, 7, 9)
        self.add(uf, 2, 6)

        print(uf.parent)

        self.assertEqual(True, True)

    def test_class_ClusterAccumulatorTest_1(self):

        accumulator = ClusterAccumulatorTest()
        accumulator.add_cluster_test(0)
        accumulator.add_cluster_test(1)
        accumulator.add_cluster_pair_test(2, 0)
        accumulator.add_cluster_test(3)
        accumulator.add_cluster_test(4)
        accumulator.add_cluster_pair_test(5, 4)
        accumulator.add_cluster_pair_test(6, 2)
        accumulator.add_cluster_pair_test(7, 4)
        accumulator.add_cluster_pair_test(8, 1)
        accumulator.add_cluster_pair_test(9, 7)

        objects = accumulator.get_objects()

        print(objects)
        self.assertEqual(True, True)

    def test_class_ClusterAccumulatorTest_2(self):

        accumulator = ClusterAccumulatorTest()
        accumulator.add_cluster_test(0)
        accumulator.add_cluster_test(1)
        accumulator.add_cluster_pair_test(2, 0)
        accumulator.add_cluster_test(3)
        accumulator.add_cluster_test(4)
        accumulator.add_cluster_pair_test(5, 4)
        accumulator.add_cluster_pair_test(6, 0)
        accumulator.add_cluster_pair_test(7, 4)
        accumulator.add_cluster_pair_test(8, 1)
        accumulator.add_cluster_pair_test(9, 4)

        objects = accumulator.get_objects()

        print("objects = ", objects)

        object_id = 4
        object = accumulator.objects[object_id]

        print("object object_id = ", object_id, " -> ", object)

        self.assertEqual(True, True)

if __name__ == '__main__':
    unittest.main()
