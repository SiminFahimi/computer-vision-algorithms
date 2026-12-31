import numpy as np
import common.kernel  as krn


def canny_edge_detection(image):
    g_mask=krn.Gaussian_kernel(2,(13,13))

    horizental_mask = krn.Custom_kernel("sobel_x")
    vertical_mask   = krn.Custom_kernel("sobel_y")

    filtered=krn.add_filter(image,g_mask)

    x_gradiant=krn.add_filter(filtered,horizental_mask)
    y_gradiant=krn.add_filter(filtered,vertical_mask)

    gradient_magnitude =np.power(np.add(np.power(x_gradiant,2),np.power(y_gradiant,2)),0.5)
    theta=np.arctan2(y_gradiant,x_gradiant) * 180 / np.pi
    theta=(theta + 180)%180
    theta=((theta+22.5)//45)*45

    edges_detected=non_max_suppression(theta,gradient_magnitude)
    strong_edges,weak_edges=two_thresholds(edges_detected)
    edges=hysteresis(strong_edges,weak_edges)

    return (gradient_magnitude ,edges)

def two_thresholds(magnitude:np.array):

    threshold2=0.3* magnitude.max()
    threshold1=0.15* magnitude.max()
    strong_edges=magnitude>threshold2
    weak_edges=np.logical_and(threshold1<magnitude,magnitude<threshold2)
    return strong_edges,weak_edges

def hysteresis(strong_edges, weak_edges):
    result = strong_edges.copy()
    stack = list(zip(*np.nonzero(strong_edges)))
    h, w = result.shape
    while stack:
        i, j = stack.pop()
        for y in range(max(i-1, 0), min(i+2, h)):
            for x in range(max(j-1, 0), min(j+2, w)):
                if weak_edges[y, x] and not result[y, x]:
                    result[y, x] = True
                    stack.append((y, x))
    return result

def non_max_suppression(theta, magnitude):
    offsets = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}
    edges = np.zeros(theta.shape)
    for i in range(1, theta.shape[0]-1):
        for j in range(1, theta.shape[1]-1):
            di, dj = offsets[int(theta[i, j]) % 180]
            if magnitude[i, j] >= max(magnitude[i+di, j+dj], magnitude[i-di, j-dj]):
                edges[i, j] = magnitude[i, j]
    return edges
