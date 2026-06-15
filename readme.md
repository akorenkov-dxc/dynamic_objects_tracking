# <span style="color:red"> Algorithm SDPS (Statistical Dynamic Points Separation)</span>

### Developed by Andrei Korenkov

## <span style="color:blue"> 1. Statistical Approach to Motion Estimation in Dynamic Scenes </span>

- **Primary Objective:**  
To estimate object motion parameters (e.g., position, velocity, and rotation) from a sequence of point clouds acquired over consecutive frames.

- **Core Idea:**  
The proposed approach exploits differences in the statistical characteristics of point clouds corresponding to dynamic and static objects to enable motion parameter estimation.

- **Motivation:**  
In ADAS systems, the primary objective is the detection, classification, and prediction of object behavior. Accurate estimation of motion parameters is a key component of this process, enabling reliable tracking and understanding of dynamic scenes.

As an initial coarse step, algorithms such as those we have considered are used. These algorithms do not operate on actual objects, but only on the points reflected from them.
Points themselves cannot be characterized by dynamic parameters, such as velocity, since they exist only within a single frame. From this perspective, the algorithms considered so far perform only data preprocessing.
In contrast, an object persists over time, with its lifetime defined by the duration of its observation. Therefore, reliable object extraction can only be achieved by analyzing a sequence of frames.
Once objects are identified, it becomes possible to estimate their dynamic properties, such as position, velocity, and orientation. Only after this stage can both the objects themselves and the points reflected from them be reliably classified as static or dynamic.
Estimating the direction of motion of dynamic objects also makes it possible to construct bounding boxes, since their orientation depends on the direction of movement.

---

## <span style="color:blue">2. Pipeline</span>

The goal is to obtain reliable detection of dynamic objects along with initial estimates of key motion parameters, such as position, velocity, and rotation in the horizontal plane.

- **Step 1**  
  The input data consist of combined point clouds extracted from the LOXO rosbag. Ground points are removed as a preprocessing step.

- **Step 2**  
  Alignment of point clouds into a common coordinate frame. In this implementation, the reference frame is defined by the first frame.

- **Step 3**  
  Points with a high likelihood of belonging to static objects are filtered out.

- **Step 4**  
  Clustering is performed using the DBSCAN algorithm. Large clusters are removed as they are unlikely to belong to dynamic objects.  
  This reduces the data volume by ~3× (or ~6× overall).

- **Step 5**  
  Clusters belonging to the same object are associated across frames.

- **Step 6**  
  Motion parameters are estimated using statistical differences between dynamic and static point clouds.

---

## <span style="color:blue"> 3. Comprehensive Explanation</span>

### Step 1. Original Data

![Original Frame](figures/original_frame.png)  
*Figure1: A point cloud corresponding to a single frame. Ground points have been removed.*

---

### Step 2. Transformation into a Common Coordinate System

![Mixed Map](figures/mixed_map.png)  
*Figure2: A point cloud formed by 20 aligned frames, showing traces of dynamic objects (“ghosts”).*

---

### Step 3. Dynamic Points Filtering

Points with a high likelihood of belonging to static objects are filtered using a spatiotemporal algorithm, reducing the data volume by approximately 50%.

Alternative filtering methods may also be used.

![Static Frame](figures/filtered_frame_static.png)  
*Figure 3: Static points in a single frame, dynamic points has beem removed.*

![Static Map](figures/static_map.png)  
*Figure 4: Static points across all frames.*

![Dynamic Frame](figures/filtered_frame_dynamic.png)  
*Figure 5: Dynamic points (and false positives statics) in a single frame.*

![Dynamic Map](figures/dynamic_map.png)  
*Figure 6: Dynamic points (and false positives statics) across all frames.*

---

### Steps 4–5. Segmentation of Point Clouds

![Segmented Frame](figures/segmented_frame.png)  
*Figure 7: Segmentation of dynamic points in a single frame.*

Large clusters are removed since they are unlikely to correspond to dynamic objects.

![Clusters on Map](figures/clusters_on_map.png)  
*Figure 8: Segmentation results visualized across frames.*

---

### Step 6. Object–Cluster Association

Clusters belonging to the same object are associated using connected component analysis. 

![Connected Components](figures/connected_components.png)
*Figure 9: Segmentation results associated across all frames.*

## <span style="color:blue"> 4. Motion Parameter Estimation</span>

The core idea behind separating static and dynamic objects is to leverage differences in the statistical 
nature of the corresponding point clouds.
Points within clusters associated with a given object are modeled as realizations of random 3D vectors. 
For static objects, the fundamental statistical properties of these variables are assumed to remain stable over time, 
while for dynamic objects they vary.

To illustrate the idea, let us consider the dynamic objects shown in Figure 10. The object on the left is faster,
while the one on the right is slower. 
It can be observed that the mean values computed over individual clusters vary significantly over time in both cases.

###  The nature of the distribution of dynamic points  

![Dynamic Clusters 1](figures/dynamic_clusters_1.png) 
*Figure 10 Illustration of the nature of dynamic objects distribution (top-left and top-right)*
  
The same trend can be observed for the dynamic objects in Figure 11.  
![Dynamic Clusters 2](figures/dynamic_clusters_2.png) 
*Figure 11: Dynamic objects (top-left and top-right), another example of points distribution*
  
### The nature of the distribution of static points  
In contrast, for static objects, the distribution of points across different clusters appears to be nearly uniform, as shown in Figure 11.
![Static Clusters](figures/static_clusters.png)  
*Figure 12:  Illustration of the nature of static objects distribution*

---

## <span style="color:blue">5. Test Results</span>

Below are the results of evaluating the algorithm on LOXO data with ground points removed.

The corresponding visualizations represent approximately one second of LiDAR observations.

The total number of points in the raw map, obtained by aligning 18 frames into a common coordinate frame, is 228,732.

For motion parameter estimation in this test experiment, a ‘naive’ approach was adopted, 
relying on tracking the centroids of point clouds associated with the same object over multiple frames.
More sophisticated statistical features were intentionally not incorporated in this experiment to allow for direct comparison with the baseline implementation.

The velocity estimates were obtained using both direct computation based on averaged object displacements and a method incorporating outlier rejection in the data.

Figure 13 presents an illustration of motion parameter estimation. Corresponding object data extracted from the logs are provided in the table below.

![Classification Objects](figures/classification_objects.png)  
*Figure 13: Objects classified as dynamic*

---
### 5.1 Results in relation to improving the quality of the static map
In this example, the total number of static points misclassified as dynamic is 2,211 and 1,162 for the two objects,
respectively, corresponding to approximately 0.015% of the total data. 

**Note:** This result surpasses all previously evaluated methods. However, a confident assessment of this approach requires experiments on a larger dataset.

### 5.2 Results of determining the motion parameters

#### Table 1: Estimated velocities for correctly classified objects

| Object | Frames | Points | Position              | Velocity (m/s)       | Speed (m/s) | Speed (km/h) |
|--------|--------|--------|-----------------------|----------------------|-------------|--------------|
| 37     | 16     | 331    | [ 0.66,  0.06,  0.62] | [8.37, -0.03, -0.12] | 8.37        | 30.13        |
| 35     | 15     | 1381   | [22.59, -2.48,  0.77] | [6.24, 0.30, -0.04]  | 6.25        | 22.50        |
| 36     | 16     | 505    | [60.03, -2.03,  1.05] | [6.08, 0.18, 0.21]   | 6.09        | 21.91        |
| 33     | 16     | 606    | [35.45, -4.48,  0.95] | [-1.42,  0.14,  0.02]| 1.43        | 5.15         |

Objects 37, 35, and 36, which are clearly vehicles, are moving from left to right. 
Object 33, likely a pedestrian, is moving in the opposite direction at approximately 5 km/h.

These results correspond to approximately one second of observation and can be considered satisfactory.

#### Table 2: Estimated velocities for incorrectly classified objects

| Object | Frames | Points | Position               | Velocity (m/s)      | Speed (m/s) | Speed (km/h) |
|--------|--------|--------|------------------------|---------------------|-------------|-------------|
| 2      | 16     | 2211   | [12.43, 12.12,  1.15]  | [2.65, -0.00, 0.07] | 2.65        | 9.55        |
| 64     | 15     | 1162   | [54.62, 13.97,  1.70]  | [-1.11, 0.21, 0.06] | 1.13        | 4.08        |

Object 2 is likely a guardrail. 
The overestimation of velocities for such objects is a common issue in LiDAR-based analysis,
caused by variations in the size of clusters associated with these objects during observation.
It is likely that the incorrect velocity estimation is caused by the limited reliability 
of the clustering algorithm. 

**Note:** The problem was resolved by incorporating outlier rejection in the velocity estimation process. 
Using a 15% outlier filtering threshold, object #2 is correctly classified as static.

Object 64 has an estimated velocity of approximately 1 m/s. For the current ‘naive’ velocity estimation approach, 
this value appears to lie near the limit of the method’s reliable accuracy. The object is also extended along the direction of motion, suggesting that the sources of estimation error are similar to those observed in other elongated structures,
as well as the strategies required for improving the performance.

---

The following example (Figure 14) illustrates false detections of dynamic objects that are not present in the scene. 
Two such falsely identified objects, #60 and #12, exhibit estimated velocities of 4.4 km/h and 3.62 km/h, respectively. 
These values provide an indirect indication of the velocity estimation error associated with the current implementation of the algorithm
![Classification Objects](figures/false_positives.png)  
*Figure 14: Objects classified as dynamic*

## 6. Conclusion

In summary, a prototype algorithm for processing LiDAR point clouds in urban environments has been developed.

The proposed method separates points associated with static and dynamic objects and enables estimation of their motion characteristics.

The algorithm demonstrates good accuracy and can be regarded as a promising approach for ADAS applications.

---

## 7. Future Work

The following directions are identified for further improvement:

- Evaluation on larger and more representative datasets  
- Incorporation of advanced statistical methods to reduce false positive rates  
- Improvement of frame-to-frame data association  
- Performance optimization using efficient spatial data structures  
- Integration of individual processing stages into a unified pipeline with runtime evaluation  
- Migration of the implementation from Python to C++  
- Deployment within a ROS 2 framework  
