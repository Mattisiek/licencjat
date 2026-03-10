import matplotlib.pyplot as plt
import numpy as np
import random
import time
from sklearn.linear_model import LinearRegression
from collections import deque
import math

maxi_self = 1e-2
maxi = 1e-5


def subdivision(points, t):
    points_temp = points.copy()
    n = len(points)
    res1 = np.empty_like(points)
    res2 = np.empty_like(points)

    res1[0] = points[0]
    res2[-1] = points[-1]

    for i in range(1, n):
        points_temp[:n-i] = (1-t)*points_temp[:n-i] + t*points_temp[1:n-i+1]
        res1[i] = points_temp[0]
        res2[-i-1] = points_temp[n-i-1]

    return res1, res2


def graph_bezier(points_list, red_lines, black_lines):
    n_samples = 1000
    plt.figure(figsize=(10, 8))
    
    t_values = np.linspace(0, 1, n_samples)

    for i in range(len(points_list)):
        control_points = points_list[i]
        
        curve_points = []
        for t in t_values:
            _, right_curve = subdivision(control_points, t)
            point_on_curve = right_curve[0]
            curve_points.append(point_on_curve)
        
        x_curve = [point[0] for point in curve_points]
        y_curve = [point[1] for point in curve_points]
        x_control = [point[0] for point in control_points]
        y_control = [point[1] for point in control_points]

        plt.plot(x_curve, y_curve, '-', linewidth=2, label=f'Bézier Curve {i+1}')
        plt.plot(x_control, y_control, 'o', linewidth=0, markersize=8, label=f'Control Points {i+1}')

    if black_lines:
        for line in black_lines:
            xs = [elem[0] for elem in line]
            ys = [elem[1] for elem in line]
            plt.plot(xs, ys, color='black', linewidth=10, marker='o', markersize=20)
    
    if red_lines:
        for line in red_lines:
            xs = [elem[0] for elem in line]
            ys = [elem[1] for elem in line]
            plt.plot(xs, ys, color='red', linewidth=10, marker='o', markersize=20)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.show()


def orientation(a, b, c):
    val = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
    if val == 0:
        return 0
    return 1 if val > 0 else 2


def is_on_section(a, b, c):
    return (min(a[0], c[0]) <= b[0] <= max(a[0], c[0]) and
            min(a[1], c[1]) <= b[1] <= max(a[1], c[1]))


def segments_cross(p1, q1, p2, q2):
    o1 = orientation(p1, q1, p2)
    o2 = orientation(q2, p1, q1)
    o3 = orientation(p1, q2, p2)
    o4 = orientation(q2, p2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and is_on_section(p1, p2, q1):
        return True
    if o2 == 0 and is_on_section(p1, q2, q1):
        return True
    if o3 == 0 and is_on_section(p2, p1, q2):
        return True
    if o4 == 0 and is_on_section(p2, q1, q2):
        return True

    return False


def split_in_k(points, k):
    res = [points[0]]

    for j in range(1, k):
        t = j / k
        _, right_curve = subdivision(points, t)
        point_on_curve = right_curve[0]
        res.append(point_on_curve)

    res.append(points[-1])
    return res


def method_1(p1, p2, k = 1000):
    # k dobrane na tyle, aby w sensownym czasie się policzyło
    split_points_1 = split_in_k(p1, k)
    split_points_2 = split_in_k(p2, k)
    res = []
    for i in range(k):
        for j in range(k):
            if segments_cross(split_points_1[i], split_points_1[i+1], split_points_2[j], split_points_2[j+1]):
                res.append([split_points_1[i], split_points_1[i+1], split_points_2[j], split_points_2[j+1]])
    return len(res) > 0, len(res), res


def method_1_self(p1, k = 1000):
    # k dobrane na tyle, aby w sensownym czasie się policzyło
    split_points = split_in_k(p1, k)
    res = []
    for i in range(k):
        for j in range(i+2, k):
            if segments_cross(split_points[i], split_points[i+1], split_points[j], split_points[j+1]):
                res.append([split_points[i], split_points[i+1], split_points[j], split_points[j+1]])
    return len(res) > 0, len(res), res


def convex_hull(points):
    points = np.unique(points, axis=0)
    if len(points) <= 1:
        return points
    
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    
    lower = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    
    upper = []
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    
    result = lower[:-1] + upper[:-1]
    result.append(result[0])
    return result


def are_convexes_crossing(convex1, convex2):
    for j in range(len(convex2)):
        o = orientation(convex1[0], convex1[1], convex2[j])
        t = 0
        for i in range(len(convex1) - 1):
            o1 = orientation(convex1[i], convex1[i+1], convex2[j])
            if o1 == 0 and is_on_section(convex1[i], convex2[j], convex1[i+1]):
                return True
            elif o1 == 0:
                t += 1
            elif o != o1:
                t += 1
        if t == 0:
            return True
    for j in range(len(convex1)):
        o = orientation(convex2[0], convex2[1], convex1[j])
        t = 0
        for i in range(len(convex2) - 1):
            o1 = orientation(convex2[i], convex2[i+1], convex1[j])
            if o1 == 0 and is_on_section(convex2[i], convex1[j], convex2[i+1]):
                return True
            elif o1 == 0:
                t += 1
            elif o != o1:
                t += 1
        if t == 0:
            return True
    for i in range(len(convex1) - 1):
        for j in range(len(convex2) - 1):
            if segments_cross(convex1[i], convex1[i+1], convex2[j], convex2[j+1]):
                return True
    return False


def min_dist_of_points(points):
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.min(distances)

def max_dist_of_points(points):
    max_x = np.max(points[:, 0])
    min_x = np.min(points[:, 0])
    max_y = np.max(points[:, 1])
    min_y = np.min(points[:, 1])

    return max(max_x - min_x, max_y - min_y)


def method_2(points1, points2):
    queue = deque()
    queue.append((points1, points2, convex_hull(points1), convex_hull(points2), 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, convex_hull_a, convex_hull_b, ind1, ind2, depth = queue.popleft()
        if not are_convexes_crossing(convex_hull_a, convex_hull_b):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi:
            res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        hull_a1 = convex_hull(a1)
        hull_a2 = convex_hull(a2)
        hull_b1 = convex_hull(b1)
        hull_b2 = convex_hull(b2)

        for i, (a, ha) in enumerate([(a1, hull_a1), (a2, hull_a2)]):
            for j, (b, hb) in enumerate([(b1, hull_b1), (b2, hull_b2)]):
                queue.append((a, b, ha, hb,
                            ind1 * 2 + i,
                            ind2 * 2 + j,
                            depth + 1))  
    return len(res) > 0, len(res), res


def method_2_self(points):
    queue = deque()
    queue.append((points, points, convex_hull(points), convex_hull(points), 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, convex_hull_a, convex_hull_b, ind1, ind2, depth = queue.popleft()
        if ind1 < ind2:
            continue
        if not are_convexes_crossing(convex_hull_a, convex_hull_b):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi_self:
            if abs(ind1 - ind2) > 1:
                res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        hull_a1 = convex_hull(a1)
        hull_a2 = convex_hull(a2)
        hull_b1 = convex_hull(b1)
        hull_b2 = convex_hull(b2)

        for i, (a, ha) in enumerate([(a1, hull_a1), (a2, hull_a2)]):
            for j, (b, hb) in enumerate([(b1, hull_b1), (b2, hull_b2)]):
                queue.append((a, b, ha, hb,
                            ind1 * 2 + i,
                            ind2 * 2 + j,
                            depth + 1))
    return len(res) > 0, len(res), res


def convex_hull_2(points, t=0.5):
    n = len(points)
    h = 1
    Q = np.zeros((n + 1, 2), dtype=np.float64)
    Q[0] = points[0]    

    for k in range(1, n):
        h = (h * t * (n - k)) / (k * (1 - t) + h * t * (n - k))
        Q[k] = (1 - h) * Q[k - 1] + h * points[k]
    
    Q[-1] = Q[0]
    return Q


def method_3(points1, points2):
    queue = deque()

    queue.append((points1, points2, convex_hull_2(points1, 1.0), convex_hull_2(points2, 1.0), 1, 1, 0))
    res = []
    
    while queue:
        current_p1, current_p2, convex_hull_a, convex_hull_b, ind1, ind2, depth = queue.popleft()
        if not are_convexes_crossing(convex_hull_a, convex_hull_b):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi:
            res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)

        hull_a1 = convex_hull_2(current_p1)
        hull_a2 = convex_hull_2(current_p1[::-1])
        hull_b1 = convex_hull_2(current_p2)
        hull_b2 = convex_hull_2(current_p2[::-1])
        
        a2 = a2[::-1]
        b2 = b2[::-1]
        for i, (a, ha) in enumerate([(a1, hull_a1), (a2, hull_a2)]):
            for j, (b, hb) in enumerate([(b1, hull_b1), (b2, hull_b2)]):
                queue.append((a, b, ha, hb, ind1 * 2 + i, ind2 * 2 + j, depth+1))
                current_p2 = current_p2[::-1]
            current_p1 = current_p1[::-1]
    return len(res) > 0, len(res), res


def method_3_self(points):
    queue = deque()
    queue.append((points, points, convex_hull_2(points, 1.0), convex_hull_2(points, 1.0), 1, 1, 0, 0, 0))
    res = []
    while queue:
        current_p1, current_p2, convex_hull_a, convex_hull_b, ind1, ind2, depth, addin_1, addin_2 = queue.popleft()
        if ind1 < ind2:
            continue

        if not are_convexes_crossing(convex_hull_a, convex_hull_b):
            continue
        
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi_self:
            if abs(ind1 - ind2) > 1:
                res.append((current_p1, current_p2))
            continue

        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        a2 = a2[::-1]
        b2 = b2[::-1]

        hull_a1 = convex_hull_2(current_p1)
        hull_a2 = convex_hull_2(current_p1[::-1])
        hull_b1 = convex_hull_2(current_p2)
        hull_b2 = convex_hull_2(current_p2[::-1])

        queue.append((a1, b1, hull_a1, hull_b1, 2*ind1+addin_1, 2*ind2+addin_2, depth+1, addin_1, addin_2))
        queue.append((a1, b2, hull_a1, hull_b2, 2*ind1+addin_1, 2*ind2+1-addin_2, depth+1, addin_1, 1-addin_2))
        queue.append((a2, b1, hull_a2, hull_b1, 2*ind1+1-addin_1, 2*ind2+addin_2, depth+1, 1-addin_1, addin_2))
        queue.append((a2, b2, hull_a2, hull_b2, 2*ind1+1-addin_1, 2*ind2+1-addin_2, depth+1, 1-addin_1, 1-addin_2))
    return len(res) > 0, len(res), res


def min_rect(points):
    tab = [float('inf'), float('-inf'), float('inf'), float('-inf')]  # [min_x, max_x, min_y, max_y]
    for elem in points:
        tab[0] = min(tab[0], elem[0])
        tab[1] = max(tab[1], elem[0])
        tab[2] = min(tab[2], elem[1])
        tab[3] = max(tab[3], elem[1])
    return tab


def are_rectangles_crossing(rect1, rect2):
    x_overlap = rect1[1] >= rect2[0] and rect2[1] >= rect1[0]
    y_overlap = rect1[3] >= rect2[2] and rect2[3] >= rect1[2]

    return x_overlap and y_overlap


def method_4(points1, points2):
    queue = deque()
    queue.append((points1, points2, 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, ind1, ind2, depth = queue.popleft()
        if not are_rectangles_crossing(min_rect(current_p1), min_rect(current_p2)):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi:
            res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        for i, a in enumerate([a1, a2]):
            for j, b in enumerate([b1, b2]):
                if are_rectangles_crossing(min_rect(a), min_rect(b)):
                    queue.append((a, b, ind1 * 2 + i, ind2 * 2 + j, depth+1))
    return len(res) > 0, len(res), res


def method_4_self(points):
    queue = deque()
    queue.append((points, points, 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, ind1, ind2, depth = queue.popleft()
        if ind1 < ind2:
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi_self:
            if abs(ind1 - ind2) > 1:
                res.append((current_p1, current_p2))
            continue
        if not are_rectangles_crossing(min_rect(current_p1), min_rect(current_p2)):
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        for i, a in enumerate([a1, a2]):
            for j, b in enumerate([b1, b2]):
                if are_rectangles_crossing(min_rect(a), min_rect(b)):
                    queue.append((a, b, ind1 * 2 + i, ind2 * 2 + j, depth+1))
    return len(res) > 0, len(res), res



def line_with_minimalized_distance(points):
    xs = [[row[0]] for row in points]
    ys = [row[1] for row in points]
    model = LinearRegression()
    model.fit(xs, ys)
    return model.coef_[0], model.intercept_


def get_rectangle(points):
    line = line_with_minimalized_distance(points)
    a1 = line[0]
    if abs(a1) < 1e-9:
        min_x, max_x, min_y, max_y = min_rect(points)
        rect = [
            [min_x, min_y],
            [min_x, max_y], 
            [max_x, max_y],
            [max_x, min_y]
        ]
        return rect
    b_max1 = points[0][1] - a1 * points[0][0]
    b_min1 = points[0][1] - a1 * points[0][0]
    for point in points:
        b = point[1] - a1 * point[0]
        b_max1 = max(b_max1, b)
        b_min1 = min(b_min1, b)
    a2 = - 1 / a1
    b_max2 = points[0][1] - a2 * points[0][0]
    b_min2 = points[0][1] - a2 * points[0][0]
    for point in points:
        b = point[1] - a2 * point[0]
        b_max2 = max(b_max2, b)
        b_min2 = min(b_min2, b)
    res = []
    for b1 in [b_min1, b_max1]:
        for b2 in [b_min2, b_max2]:
            x = (b2-b1) / (a1-a2)
            res.append([x, a1 * x + b1])
    return res


def convex_hull_3(points):
    return convex_hull(get_rectangle(points))


def method_5(points1, points2):
    queue = deque()
    queue.append((points1, points2, 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, ind1, ind2, depth = queue.popleft()
        if not are_convexes_crossing(convex_hull_3(current_p1), convex_hull_3(current_p2)):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi:
            res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        for i, a in enumerate([a1, a2]):
            for j, b in enumerate([b1, b2]):
                queue.append((a, b, ind1 * 2 + i, ind2 * 2 + j, depth+1))
    return len(res) > 0, len(res), res



def method_5_self(points):
    queue = deque()
    queue.append((points, points, 1, 1, 0))
    res = []
    while queue:
        current_p1, current_p2, ind1, ind2, depth = queue.popleft()
        if ind1 < ind2:
            continue
        if not are_convexes_crossing(convex_hull_3(current_p1), convex_hull_3(current_p2)):
            continue
        if min(max_dist_of_points(current_p1), max_dist_of_points(current_p2)) <= maxi_self:
            if abs(ind1 - ind2) > 1:
                res.append((current_p1, current_p2))
            continue
        a1, a2 = subdivision(current_p1, 0.5)
        b1, b2 = subdivision(current_p2, 0.5)
        
        for i, a in enumerate([a1, a2]):
            for j, b in enumerate([b1, b2]):
                queue.append((a, b, ind1 * 2 + i, ind2 * 2 + j, depth+1))
    return len(res) > 0, len(res), res


def generate_tests():
    methods = (method_2, method_3, method_4, method_5)
    methods_self = (method_2_self, method_3_self, method_4_self, method_5_self)
    t = [0] * len(methods)
    t_self = [0] * len(methods_self)
    range1 = 1
    range2 = 10
    range3 = 5
    for _ in range(range1):
        r1 = [[random.random() * range2 - range2/2, random.random() * range2 - range2/2] for j in range(range3)]
        r2 = [[random.random() * range2 - range2/2, random.random() * range2 - range2/2] for j in range(range3)]
        r1 = np.array([tuple(elem) for elem in r1])
        r2 = np.array([tuple(elem) for elem in r2])
        wynik1 = method_1(r1, r2)
        for ind in range(len(methods)):
            method = methods[ind % len(methods)]
            t0 = time.time()
            if wynik1 != method(r1, r2):
                print(ind, "metoda 1: ", wynik1, f"metoda {method}: ", method(r1, r2))
                print(r1)
                print(r2)
            t[ind] += (time.time() - t0)
        wynik1_self = method_1_self(r1, False)
        for ind in range(len(methods_self)):
            t0 = time.time()
            method_self = methods_self[ind % len(methods_self)]
            if wynik1_self != method_self(r1):
                print(ind, "metoda 1: ", wynik1_self, f"metoda {method}: ", method_self(r1))
                print(r1)
            t_self[ind] += (time.time() - t0)
    print(t)
    print(t_self)

tests = [
    [
        np.array([[0., 0.], [0., 1.], [2., 1.], [2., 0.]]),
        np.array([[1., 0.], [1., 1.], [3., 1.], [3., 0.]]),
        1
    ],
    [
        np.array([[0., 0.], [0., 1.], [2., 1.], [2., 0.]]),
        np.array([[10., 0.], [10., 1.], [30., 1.], [30., 0.]]),
        0
    ],
    [
        np.array([[11., 98.], [2., 58.], [6., 42.], [11., 30.], [30., 6.], [60., 4.], [97., 24.], [99., 32.], [99., 98.]]),
        np.array([[22., 92.], [3., 73.], [8., 57.], [14., 48.], [48., 16.], [59., 10.], [72., 7.], [93., 22.], [81., 87.], [75., 98.]]),
        0
    ],
    [
        np.array([[-48.03161073, 29.64780524], [-39.01229046, -38.22798382], [-11.79673501, -42.30721655], [12.5881631, -44.63717507], [35.23854631, -0.50600839], [37.2872961, 32.42161151], [12.53123799, 46.60541738]]),
        np.array([[-49.85031971, 31.61768776], [-43.6419189, -27.46727501], [5.01711977, -48.19413292], [40.23586509, -41.43448314], [33.52218447, 45.43865781], [24.29149833, 48.83768559], [-42.63262582, 46.88632386]]),
        1
    ],
    [
        np.array([[11.194092879293471, -37.50144745873685], [40.52970394893866, -12.808985472228109], [15.06342822930202, -8.491354552312878], [-48.094296318058426, -46.6821101563612], [-7.913446541003367, -36.53010027937633], [7.242480294361457, 11.324186960393078], [-19.75124309953352, -14.805567681421806], [38.13061350789029, 34.70374504272722], [-9.694210559822537, -19.45203208618421], [-1.3215620247293742, 33.91750681791265], [38.00936196855383, -40.812243036261144], [15.912382816913947, -7.84415152309014], [-34.7416763078659, -7.372053394187127], [13.707372264146933, -6.075063897796085], [-15.968442795101353, -45.59333951742357], [47.937277403346826, 1.543365643037916], [40.71540721362328, -32.567430989587166], [-2.919283849034457, -26.14469702586132], [-21.98212558354823, 24.63756222894318], [-12.923609782803993, -33.62873369488203]]),
        np.array([[6.442047023705456, -13.903585723773936], [47.063354698028746, 23.37244049057449], [18.122851526997223, 41.17544201062617], [-14.715845063149537, 28.02025744433145], [-29.780744865807407, 42.65289424826125], [18.94374344876728, -10.145175440244849], [-3.2666246971544197, 8.965904631899448], [2.4589080838358726, -42.5376800444516], [45.83117129074131, -11.269688241880239], [25.35102027008503, 44.47618322832909], [28.25468719275439, 12.44843126536368], [-26.14264203797303, 24.828770319363272], [-1.7259921576546873, 45.78910712608109], [46.45380502390215, 47.67298587430645], [35.335638197008294, 14.992989607121771], [-12.917981798332903, 9.520908009527595], [-3.741448662027622, -2.343031685090125], [31.51397422371373, -33.2900321759806], [-36.60838245343496, 31.16088966179929], [-26.797677140610134, -0.11828576825885051]]),
        1
    ],    
    [
        np.array([[0., 0.], [3., 0.]]),
        np.array([[0.5, -1.], [0.5, 1.]]),
        1
    ],
    [
        np.array([[0., 0.], [0.5, 0.5], [1.5, -0.5], [2., 0.]]),
        np.array([[0.01, 0.], [0.51, 0.49], [1.49, -0.49], [1.99, 0.]]),
        1
    ],
    [
        np.array([[0, 0], [0.3, 0.9], [0.7, 0.9], [1, 0]]),
        np.array([[0.005, 0.005], [0.305, 0.895], [0.695, 0.905], [0.995, -0.005]]),
        1
    ],
    [
        np.array([[0., 0.], [0.5, 0.5], [1., 0.]]),
        np.array([[0.01, 0], [0.51, 0.49], [1.01, 0]]),
        1
    ],
    [
        np.array([[0., 0.], [0., 1.], [2., 1.], [2., 0.]]),
        np.array([[0., 0.000001], [0., 1.], [2., 1.], [2., 0.000001]]),
        0
    ],
    [
        np.array([[30.709275983957724, 48.12981640645198], [45.454956697591854, 35.512023985670865], [-45.118116730134005, 31.745853750069614], [29.40570357881039, 31.716935598405087], [36.92252227331255, -11.687782905415581], [21.901011454933027, -32.66879010828001], [28.238808520164213, 21.263113261302266], [22.38407716909117, -31.09697289573472], [18.393116351466674, -32.115573136280595], [-37.17698271455563, -14.60192485738201], [-14.747403701744823, -40.22885455643065], [7.983312372175213, -48.24591581083028], [27.704915063299495, -35.29855664027627], [-13.922163117744212, 6.426415755559532], [-14.44643360294657, 22.90276126873404], [23.106979051966107, 27.765805257746365], [38.07240667755809, -42.01288519367458], [27.521517125634304, 14.141184199593965], [-17.445574665010312, -26.212209452302794], [6.247746018104763, 39.405931832293305], [20.208818873830097, 34.15699871463947], [-28.89164148028839, 0.48765724898722596], [23.61687465723446, -43.62806159247437], [30.166055699326293, -19.632417628900512], [1.7642474564720345, 28.683862934380173], [49.86007919142932, -40.01779765373745], [-29.841157036882404, -24.620411806813603], [-10.284144690366738, 20.38347549601491], [15.840893065866197, -1.475615133184668], [-10.240555335002647, -0.8015270291624716], [18.879901052624717, 19.211213178625613], [1.749156976224043, -45.441738454621884], [16.822767596286496, -5.994253499673476], [-26.222923065260073, -36.657174377708856], [-43.68964246719273, -32.97081613796892], [-19.607062184480284, 42.32391779094445], [16.14121829893425, -45.830278190016394], [-6.2125068794603635, -32.50442553270412], [-1.756235596499181, -24.58469478920351], [-47.27585422853221, 7.3067324098182596], [37.27585615865584, -48.45028669552202], [-9.445165530313538, 36.51387330292451], [-48.28234036907809, 32.12162293210535], [0.6626086695501385, -28.94871097416759], [-28.384590863686864, -41.95952834915333], [-34.80877540599199, 46.28041852787298], [-21.506113598118905, 22.198324410797227], [22.733448933054248, -28.64208818935846], [-47.21740707613713, -40.42108423333958], [-39.14265532594483, 19.792321896610815]]),
        np.array([[-12.87682772587592, 15.114909847094879], [46.838313908640444, 1.513297040940273], [-40.87648431861099, -41.235069412910676], [5.167934242285419, 30.012254741899596], [-48.25478460730368, -4.550405783459922], [41.111255404581826, 2.172408785431479], [-46.03899490386275, -32.127573073392135], [-41.07819703476461, 18.0734371244544], [6.687414937926164, 5.965570887919512], [49.890780752840314, 14.77775642363666], [18.932302527712324, 36.87546893778159], [-39.66385661756526, 9.478396424053685], [43.083405024322616, -2.487881165900916], [12.713607174150724, 5.860886209843329], [-11.696016498524386, -6.536523199894162], [-27.818392917966083, -36.07359156178581], [-13.535247952346872, -12.078140910211843], [8.3435027974025, 8.779811018387548], [-41.12340276699005, 1.476916727562724], [33.47035796799605, 29.467092952382274], [-8.92610359381517, -16.432627680197797], [-23.57314733690574, -3.2643105387336604], [-28.858418826140596, 19.397563649805832], [-40.91609564226947, 10.288144338901127], [27.146185422965544, -32.263301788477264], [-13.002951778144002, 48.43791370442413], [-13.551964674186912, 14.958801000625584], [-2.9324710356483976, 22.212793901407835], [-31.994562394342886, -12.095472291236334], [7.380182236804401, 31.082838695480348], [27.805441600486986, 19.911117805304286], [-5.184221529464537, 16.0333778740862], [-14.515025039811214, 22.74730090072258], [11.56392497172073, 0.4758135197567199], [38.60182636692706, 7.665296605269653], [-0.30037299415778307, 29.710714189705783], [-39.16254665560518, -6.351750273601539], [-26.58651459164122, 15.772012610287604], [45.10261463998731, -1.84287095541292], [22.238054003423116, -4.50976140072742], [-38.07079728742629, -49.77653285789875], [-37.567861681922075, 7.884621466984868], [-6.525508805109624, -9.65103142932523], [-1.3597007767867453, 1.2200735817552513], [1.1352544956380939, -30.932393246315915], [3.3049869313326212, 15.152617580129785], [-15.781359153355666, -16.144310730876313], [-11.557795166533523, -12.45046433262349], [14.181406027526975, -24.61113494187952], [-29.040123095532756, 12.237970556252279]]),
        0
    ],
    [
        np.array([[-40.95705586367756, 23.97995529849601], [-11.557556054838834, 29.518780521923688], [-31.81477492768854, 3.2850425909071532], [26.914721756757714, -32.15096754171245], [-34.764277126951626, 2.607333275295119], [-14.448104169557453, -0.43516650747157115], [12.25435045754513, -31.75992335484881], [49.66746637930069, -13.58670083993595], [-20.93369874406984, -13.066686557453032], [6.9614642582859005, -49.103111195638085], [-33.71276162931669, -47.22739239794883], [45.6552047286184, -12.44166967108525], [-23.140594546530004, -7.547927089973747], [44.154340511555574, 20.921150329210533], [-45.148843991986745, 21.020709189747095], [-12.024269213763148, -15.386145085369442], [18.6054845059638, -44.740956537325275], [-21.15135663129649, -49.255543777390834], [-47.11142526607394, -28.78047429056131], [-5.947331716871027, 7.001266192001388], [-15.484564850384217, 31.23563620828817], [39.64554940115528, 19.849507675236538], [-47.93041467541962, -36.22153654290574], [1.5418291065207086, 24.145844000815686], [-49.10766238656008, -46.06193086521638], [30.206385613276183, 48.900734862439634], [22.177190392999734, 41.34962941695953], [21.062596046611375, 29.007917895542093], [-38.45342101738488, 33.087051856128554], [-41.96988510428066, -13.971532404243362], [29.2461880818976, -29.17796997805543], [35.86480844607742, -29.04242917827987], [8.9172956659445, -41.86407758080841], [15.864124866965113, 37.21183301876539], [4.895320772640808, 48.28485613372028], [45.94120632040058, 14.055773016508383], [-41.4248666888888, -26.385683053381868], [-33.806297289149754, -6.273032963045502], [22.36255960091698, 40.78517226148307], [17.975950295576297, 8.847863360838403], [43.89830935373095, -35.96370221898939], [-0.6237631881152197, -20.105019683669877], [-25.908881405264626, 31.784916249530596], [-13.9490178039295, -45.68720697773927], [-37.51772563121077, -7.665326998298717], [-47.837135294641186, 28.019161378810878], [23.82793079899696, 16.987649057603278], [43.03839528188857, 39.95809615404136], [2.7462012530277278, 29.010533009161293], [-10.087934687439173, -43.27055438737308]]),
        np.array([[12.76530240337658, 8.953823644640202], [34.98405469608652, 36.31456087173571], [-41.528149261323755, 29.356854249682073], [41.80188105714842, 13.181152626726245], [-0.624765907487955, -9.458197314929642], [-41.96980162547289, -8.046709695124179], [31.618129996072298, 6.120294057194052], [-9.844541091463341, -24.290101859556724], [-44.28177204552208, -34.81767673184262], [1.0070195511748707, 7.203379395874762], [12.798655849040564, -1.174793582918845], [18.664303538988648, 40.71764628019761], [-8.069457892738022, -25.559137477631378], [18.930728061309594, 6.707388938325522], [30.472570332957133, -37.80217007588209], [18.286626753030532, 39.15643606633425], [-4.452202122158113, 38.21419558367296], [-28.059785155229456, -40.43253262682004], [35.614107016594446, 21.992162751747685], [27.255351600477567, 28.329254554202194], [6.839116602589634, 9.258857648635441], [-9.088473445762105, -19.71272669510189], [-4.100255223065638, 47.20730336740206], [9.644549474326936, 35.938956564484954], [-11.199724200593216, 38.50799609233991], [-22.306419519397036, 20.35857348630536], [42.17875381895561, 27.612590511873307], [46.100837405170466, -43.62458082648466], [5.2763153957443905, -41.79981521594962], [35.408230696915126, -38.311703880286174], [-13.590466192393656, 38.42738698587223], [-35.866608025974855, -49.54633591872554], [10.94076683555518, 22.443279942590763], [-31.298794229690763, -18.389335333111635], [43.78370494795416, -12.41534653944101], [-35.12562447969372, 38.840276718156446], [23.17455081185335, -34.06070967008444], [-29.883621179078578, 2.9770340516673954], [2.5556652059148277, 30.370653093752978], [0.0393198040654994, -23.77991528886263], [39.36588986567506, 23.28935134144683], [48.1543764858495, 39.65199787254517], [-17.3942333453859, 39.71877077528089], [10.448444033173566, -38.58396774908574], [-43.76859344213524, -48.81134076785856], [26.134426502623313, -31.470433552940747], [-42.74583601324085, 30.348759949249], [45.59625255810056, 37.39600402344868], [1.8148136637298506, -12.215337506232657], [43.804220004383296, -28.50762058682542]]),
        17
    ],
]

tests_self = [
    [
        np.array([[0., 0.], [0., 1.], [2., 1.], [2., 0.]]),
        0
    ],
    [
        np.array([[-0.4324171 ,  0.16138271], [-0.21095949,  0.14751078], [-0.132103  , -0.06550078], [0.15380834, 0.25218536], [-0.43761338,  0.21815137], [-0.20772959,  0.00925774], [-0.46171346, -0.24944479], [0.41953906, 0.10611401], [-0.04144402, -0.25634309], [ 0.06914322, -0.19119869], [-0.1614707 , -0.19213019], [ 0.39133592, -0.3443476 ], [ 0.19352911, -0.28710485], [-0.27263237,  0.28029445], [-0.29973074,  0.16007294], [-0.11195636, -0.42832025], [ 0.41889128, -0.15919505], [ 0.07283025, -0.29056652], [0.10903895, 0.41195631], [0.08374039, 0.17866041]]),
        0
    ],
    [
        np.array([[-0.07504105, -0.38915921], [0.20026069, 0.28478364], [-0.4993155 ,  0.46282568], [ 0.45491323, -0.32440534], [-0.14479046, -0.33359169], [-0.07435419, -0.22942471], [0.21801985, 0.26280129], [ 0.17913495, -0.30722765], [ 0.01185509, -0.12450503], [ 0.05487208, -0.29323982], [0.14680875, 0.42501235], [ 0.117203  , -0.44529626], [ 0.24164355, -0.12787421], [-0.45757829,  0.17113647], [0.47862658, 0.01178101], [0.11138854, 0.25473094], [-0.13750683,  0.36933005], [ 0.32814279, -0.12436036], [-0.41638317,  0.28406018], [0.46405245, 0.41085073]]),
        0
    ],
    [
        np.array([[ 0.11194093, -0.37501447], [ 0.40529704, -0.12808985], [ 0.15063428, -0.08491355], [-0.48094296, -0.4668211 ], [-0.07913447, -0.365301  ], [0.0724248 , 0.11324187], [-0.19751243, -0.14805568], [0.38130614, 0.34703745], [-0.09694211, -0.19452032], [-0.01321562,  0.33917507], [ 0.38009362, -0.40812243], [ 0.15912383, -0.07844152], [-0.34741676, -0.07372053], [ 0.13707372, -0.06075064], [-0.15968443, -0.4559334 ], [0.47937277, 0.01543366], [ 0.40715407, -0.32567431], [-0.02919284, -0.26144697], [-0.21982126,  0.24637562], [-0.1292361 , -0.33628734]]),
        2
    ],
    [
        np.array([[ 0.06442047, -0.13903586], [0.47063355, 0.2337244 ], [0.18122852, 0.41175442], [-0.14715845,  0.28020257], [-0.29780745,  0.42652894], [ 0.18943743, -0.10145175], [-0.03266625,  0.08965905], [ 0.02458908, -0.4253768 ], [ 0.45831171, -0.11269688], [0.2535102 , 0.44476183], [0.28254687, 0.12448431], [-0.26142642,  0.2482877 ], [-0.01725992,  0.45789107], [0.46453805, 0.47672986], [0.35335638, 0.1499299 ], [-0.12917982,  0.09520908], [-0.03741449, -0.02343032], [ 0.31513974, -0.33290032], [-0.36608382,  0.3116089 ], [-0.26797677, -0.00118286]]),
        3
    ],
    [
        np.array([[0.30709276, 0.48129816], [0.45454957, 0.35512024], [-0.45118117,  0.31745854], [0.29405704, 0.31716936], [ 0.36922522, -0.11687783], [ 0.21901011, -0.3266879 ], [0.28238809, 0.21263113], [ 0.22384077, -0.31096973], [ 0.18393116, -0.32115573], [-0.37176983, -0.14601925], [-0.14747404, -0.40228855], [ 0.07983312, -0.48245916], [ 0.27704915, -0.35298557], [-0.13922163,  0.06426416], [-0.14446434,  0.22902761], [0.23106979, 0.27765805], [ 0.38072407, -0.42012885], [0.27521517, 0.14141184], [-0.17445575, -0.26212209], [0.06247746, 0.39405932], [0.20208819, 0.34156999], [-0.28891641,  0.00487657], [ 0.23616875, -0.43628062], [ 0.30166056, -0.19632418], [0.01764247, 0.28683863], [ 0.49860079, -0.40017798], [-0.29841157, -0.24620412], [-0.10284145,  0.20383475], [ 0.15840893, -0.01475615], [-0.10240555, -0.00801527], [0.18879901, 0.19211213], [ 0.01749157, -0.45441738], [ 0.16822768, -0.05994253], [-0.26222923, -0.36657174], [-0.43689642, -0.32970816], [-0.19607062,  0.42323918], [ 0.16141218, -0.45830278], [-0.06212507, -0.32504426], [-0.01756236, -0.24584695], [-0.47275854,  0.07306732], [ 0.37275856, -0.48450287], [-0.09445166,  0.36513873], [-0.4828234 ,  0.32121623], [ 0.00662609, -0.28948711], [-0.28384591, -0.41959528], [-0.34808775,  0.46280419], [-0.21506114,  0.22198324], [ 0.22733449, -0.28642088], [-0.47217407, -0.40421084], [-0.39142655,  0.19792322]]),
        2
    ],
    [
        np.array([[-0.12876828,  0.1511491 ], [0.46838314, 0.01513297], [-0.40876484, -0.41235069], [0.05167934, 0.30012255], [-0.48254785, -0.04550406], [0.41111255, 0.02172409], [-0.46038995, -0.32127573], [-0.41078197,  0.18073437], [0.06687415, 0.05965571], [0.49890781, 0.14777756], [0.18932303, 0.36875469], [-0.39663857,  0.09478396], [ 0.43083405, -0.02487881], [0.12713607, 0.05860886], [-0.11696016, -0.06536523], [-0.27818393, -0.36073592], [-0.13535248, -0.12078141], [0.08343503, 0.08779811], [-0.41123403,  0.01476917], [0.33470358, 0.29467093], [-0.08926104, -0.16432628], [-0.23573147, -0.03264311], [-0.28858419,  0.19397564], [-0.40916096,  0.10288144], [ 0.27146185, -0.32263302], [-0.13002952,  0.48437914], [-0.13551965,  0.14958801], [-0.02932471,  0.22212794], [-0.31994562, -0.12095472], [0.07380182, 0.31082839], [0.27805442, 0.19911118], [-0.05184222,  0.16033378], [-0.14515025,  0.22747301], [0.11563925, 0.00475814], [0.38601826, 0.07665297], [-0.00300373,  0.29710714], [-0.39162547, -0.0635175 ], [-0.26586515,  0.15772013], [ 0.45102615, -0.01842871], [ 0.22238054, -0.04509761], [-0.38070797, -0.49776533], [-0.37567862,  0.07884621], [-0.06525509, -0.09651031], [-0.01359701,  0.01220074], [ 0.01135254, -0.30932393], [0.03304987, 0.15152618], [-0.15781359, -0.16144311], [-0.11557795, -0.12450464], [ 0.14181406, -0.24611135], [-0.29040123,  0.12237971]]),
        10
    ],
    [
        np.array([[-0.40957056,  0.23979955], [-0.11557556,  0.29518781], [-0.31814775,  0.03285043], [ 0.26914722, -0.32150968], [-0.34764277,  0.02607333], [-0.14448104, -0.00435167], [ 0.1225435 , -0.31759923], [ 0.49667466, -0.13586701], [-0.20933699, -0.13066687], [ 0.06961464, -0.49103111], [-0.33712762, -0.47227392], [ 0.45655205, -0.1244167 ], [-0.23140595, -0.07547927], [0.44154341, 0.2092115 ], [-0.45148844,  0.21020709], [-0.12024269, -0.15386145], [ 0.18605485, -0.44740957], [-0.21151357, -0.49255544], [-0.47111425, -0.28780474], [-0.05947332,  0.07001266], [-0.15484565,  0.31235636], [0.39645549, 0.19849508], [-0.47930415, -0.36221537], [0.01541829, 0.24145844], [-0.49107662, -0.46061931], [0.30206386, 0.48900735], [0.2217719 , 0.41349629], [0.21062596, 0.29007918], [-0.38453421,  0.33087052], [-0.41969885, -0.13971532], [ 0.29246188, -0.2917797 ], [ 0.35864808, -0.29042429], [ 0.08917296, -0.41864078], [0.15864125, 0.37211833], [0.04895321, 0.48284856], [0.45941206, 0.14055773], [-0.41424867, -0.26385683], [-0.33806297, -0.06273033], [0.2236256 , 0.40785172], [0.1797595 , 0.08847863], [ 0.43898309, -0.35963702], [-0.00623763, -0.2010502 ], [-0.25908881,  0.31784916], [-0.13949018, -0.45687207], [-0.37517726, -0.07665327], [-0.47837135,  0.28019161], [0.23827931, 0.16987649], [0.43038395, 0.39958096], [0.02746201, 0.29010533], [-0.10087935, -0.43270554]]),
        7
    ],
    [
        np.array([[0.12765302, 0.08953824], [0.34984055, 0.36314561], [-0.41528149,  0.29356854], [0.41801881, 0.13181153], [-0.00624766, -0.09458197], [-0.41969802, -0.0804671 ], [0.3161813 , 0.06120294], [-0.09844541, -0.24290102], [-0.44281772, -0.34817677], [0.0100702 , 0.07203379], [ 0.12798656, -0.01174794], [0.18664304, 0.40717646], [-0.08069458, -0.25559137], [0.18930728, 0.06707389], [ 0.3047257, -0.3780217], [0.18286627, 0.39156436], [-0.04452202,  0.38214196], [-0.28059785, -0.40432533], [0.35614107, 0.21992163], [0.27255352, 0.28329255], [0.06839117, 0.09258858], [-0.09088473, -0.19712727], [-0.04100255,  0.47207303], [0.09644549, 0.35938957], [-0.11199724,  0.38507996], [-0.2230642 ,  0.20358573], [0.42178754, 0.27612591], [ 0.46100837, -0.43624581], [ 0.05276315, -0.41799815], [ 0.35408231, -0.38311704], [-0.13590466,  0.38427387], [-0.35866608, -0.49546336], [0.10940767, 0.2244328 ], [-0.31298794, -0.18389335], [ 0.43783705, -0.12415347], [-0.35125624,  0.38840277], [ 0.23174551, -0.3406071 ], [-0.29883621,  0.02977034], [0.02555665, 0.30370653], [ 0.0003932 , -0.23779915], [0.3936589 , 0.23289351], [0.48154376, 0.39651998], [-0.17394233,  0.39718771], [ 0.10448444, -0.38583968], [-0.43768593, -0.48811341], [ 0.26134427, -0.31470434], [-0.42745836,  0.3034876 ], [0.45596253, 0.37396004], [ 0.01814814, -0.12215338], [ 0.4380422 , -0.28507621]]),
        10
    ]
]

def print_latex_output():
    methods_all = [method_1, method_2, method_3, method_4, method_5]
    methods_all_self = [method_1_self, method_2_self, method_3_self, method_4_self, method_5_self]

    idxs = [0,1,2,3,4,5,6,7,8,9,10,11]
    res = [[[0, 0] for _ in range(len(tests))] for _ in range(len(methods_all))]

    for i, method in enumerate(methods_all):
        for j, test in enumerate(tests):
            t0 = time.time()
            wynik = method(test[0], test[1])
            t0 = time.time() - t0
            wynik_string = "TAK" if wynik[0] else "NIE"
            res[i][j] = (t0, wynik[1])

    for i in range(len(idxs)):
        out = f"{idxs[i]+1}"
        for j in range(len(res)):
            out += f" & {('%.3f' % res[j][idxs[i]][0])}s"
        out +=  f" \\\\"
        print(out)

    print()
    out = f"Łącznie"
    for j in range(len(res)):
        total_time = sum(result[0] for result in res[j])
        out += f" & {('%.3f' % total_time)}s "    
    out +=  f" \\\\"

    print(out)

    for _ in range(10):
        print()
    
    for i in range(len(idxs)):
        out = f"{idxs[i]+1}"
        for j in range(len(res)):
            if res[j][i][1] != tests[i][2]:
                out += f" & \\textbf{{{res[j][i][1]}}}"
            else:
                out += f" & {res[j][i][1]}"

        out +=  f" & \\textbf{{{tests[i][2]}}} \\\\"
        print(out)


    for _ in range(10):
        print()

    idxs = [0,1,2,3,4,5,6,7,8]
    res = [[[0, 0] for _ in range(len(tests))] for _ in range(len(methods_all_self))]
    for i, method in enumerate(methods_all_self):
        for j, test in enumerate(tests_self):
            t0 = time.time()
            wynik = method(test[0])
            
            t0 = time.time() - t0
            wynik_string = "TAK" if wynik[0] else "NIE"
            res[i][j] = (t0, wynik[1])

    for i in range(len(idxs)):
        out = f"{idxs[i]+1}"
        for j in range(len(res)):
            out += f" & {('%.3f' % res[j][idxs[i]][0])}s"
        out +=  f" \\\\"
        print(out)

    print()
    out = f"Łącznie"
    for j in range(len(res)):
        total_time = sum(result[0] for result in res[j])
        out += f" & {('%.3f' % total_time)}s "
    
    out +=  f" \\\\"
    print(out)

    for _ in range(10):
        print()
    
    for i in range(len(idxs)):
        out = f"{idxs[i]+1}"
        for j in range(len(res)):
            if res[j][i][1] != tests_self[i][1]:
                out += f" & \\textbf{{{res[j][i][1]}}}"
            else:
                out += f" & {res[j][i][1]}"
        out +=  f" & \\textbf{{{tests_self[i][1]}}} \\\\"
        print(out)

def graph_tests():
    k = 4
    test_1_for_ilustration = tests[0][0]
    test_2_for_ilustration = tests[0][1]
    _, _, res = method_1(test_1_for_ilustration, test_2_for_ilustration, k)
    res_to_graph_1 = []
    split_points_1 = split_in_k(test_1_for_ilustration, k)
    split_points_2 = split_in_k(test_2_for_ilustration, k)
    res_to_graph_2 = []
    for elem in res:
        res_to_graph_1.append([elem[0], elem[1]])
        res_to_graph_1.append([elem[2], elem[3]])
    for i in range(1, len(split_points_1)):
        res_to_graph_2.append([split_points_1[i-1], split_points_1[i]])
    for i in range(1, len(split_points_2)):
        res_to_graph_2.append([split_points_2[i-1], split_points_2[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)



    a1, a2 = subdivision(test_1_for_ilustration, 0.5)
    b1, b2 = subdivision(test_2_for_ilustration, 0.5)

    a3, a4 = subdivision(a1, 0.5)
    a5, a6 = subdivision(a2, 0.5)

    b3, b4 = subdivision(b1, 0.5)
    b5, b6 = subdivision(b2, 0.5)
    hull_a1 = convex_hull(a1)
    hull_a2 = convex_hull(a2)
    hull_a3 = convex_hull(a3)
    hull_a4 = convex_hull(a4)
    hull_a5 = convex_hull(a5)
    hull_a6 = convex_hull(a6)

    hull_b1 = convex_hull(b1)
    hull_b2 = convex_hull(b2)
    hull_b3 = convex_hull(b3)
    hull_b4 = convex_hull(b4)
    hull_b5 = convex_hull(b5)
    hull_b6 = convex_hull(b6)

    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a2]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b1]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)


    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a5]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b4]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)




    a1, a2 = subdivision(test_1_for_ilustration, 0.5)
    b1, b2 = subdivision(test_2_for_ilustration, 0.5)
    hull_a = convex_hull_2(test_1_for_ilustration[::-1])
    hull_b = convex_hull_2(test_2_for_ilustration)
    hull_a1 = convex_hull_2(a1)
    hull_a2 = convex_hull_2(a1[::-1])
    hull_a3 = convex_hull_2(a2)
    hull_a4 = convex_hull_2(a2[::-1])
    hull_b1 = convex_hull_2(b1)
    hull_b2 = convex_hull_2(b1[::-1])
    hull_b3 = convex_hull_2(b2)
    hull_b4 = convex_hull_2(b2[::-1])

    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)




    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a5]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b2]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)


    a1, a2 = subdivision(test_1_for_ilustration, 0.5)
    b1, b2 = subdivision(test_2_for_ilustration, 0.5)
    a3, a4 = subdivision(a1, 0.5)
    a5, a6 = subdivision(a2, 0.5)

    b3, b4 = subdivision(b1, 0.5)
    b5, b6 = subdivision(b2, 0.5)


    hull_a1 = min_rect(a1)
    hull_a2 = min_rect(a2)
    hull_a3 = min_rect(a3)
    hull_a4 = min_rect(a4)
    hull_a5 = min_rect(a5)
    hull_a6 = min_rect(a6)
    hull_b1 = min_rect(b1)
    hull_b2 = min_rect(b2)
    hull_b3 = min_rect(b3)
    hull_b4 = min_rect(b4)
    hull_b5 = min_rect(b5)
    hull_b6 = min_rect(b6)

    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a2]:
        min_x, max_x, min_y, max_y = ch

        corners = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        for i in range(0, len(corners)):
            res_to_graph_1.append([corners[i-1], corners[i]])

    for ch in [hull_b1]:
        min_x, max_x, min_y, max_y = ch

        corners = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        for i in range(0, len(corners)):
            res_to_graph_2.append([corners[i-1], corners[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)


    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a5]:
        min_x, max_x, min_y, max_y = ch

        corners = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        for i in range(0, len(corners)):
            res_to_graph_1.append([corners[i-1], corners[i]])

    for ch in [hull_b4]:
        min_x, max_x, min_y, max_y = ch

        corners = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        for i in range(0, len(corners)):
            res_to_graph_2.append([corners[i-1], corners[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)






    a1, a2 = subdivision(test_1_for_ilustration, 0.5)
    b1, b2 = subdivision(test_2_for_ilustration, 0.5)
    a3, a4 = subdivision(a1, 0.5)
    a5, a6 = subdivision(a2, 0.5)

    b3, b4 = subdivision(b1, 0.5)
    b5, b6 = subdivision(b2, 0.5)

    hull_a1 = convex_hull_3(a1)
    hull_a2 = convex_hull_3(a2)
    hull_a3 = convex_hull_3(a3)
    hull_a4 = convex_hull_3(a4)
    hull_a5 = convex_hull_3(a5)
    hull_a6 = convex_hull_3(a6)
    hull_b1 = convex_hull_3(b1)
    hull_b2 = convex_hull_3(b2)
    hull_b3 = convex_hull_3(b3)
    hull_b4 = convex_hull_3(b4)
    hull_b5 = convex_hull_3(b5)
    hull_b6 = convex_hull_3(b6)

    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a2]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b1]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)

    
    res_to_graph_1= []
    res_to_graph_2= []
    for ch in [hull_a5]:
        for i in range(1, len(ch)):
            res_to_graph_1.append([ch[i-1], ch[i]])

    for ch in [hull_b4]:
        for i in range(1, len(ch)):
            res_to_graph_2.append([ch[i-1], ch[i]])
    graph_bezier([test_1_for_ilustration, test_2_for_ilustration], res_to_graph_1, res_to_graph_2)


# generate_tests()
# print_latex_output()
# graph_tests()