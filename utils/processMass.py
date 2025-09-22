import numpy as np
from scipy.signal import medfilt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from matplotlib import pyplot as plt
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator
from sklearn.preprocessing import StandardScaler


def hampel_filter(data, window_size=5, threshold=2):
    """
    Perform Hampel filtering to detect and replace outliers in 1D data.

    Parameters:
    - data (numpy array or list): The input 1D data to be processed.
    - window_size (int): Size of the sliding window for outlier detection (default is 5).
    - threshold (float): Threshold for outlier detection, based on the median absolute deviation (default is 2).

    Returns:
    - filtered_data (numpy array): The data with outliers replaced by the median of the sliding window.
    - outlier_flags (numpy array): A boolean array indicating the positions of detected outliers.
    """
    filtered_data = medfilt(data, kernel_size=window_size)
    residual = np.abs(data - filtered_data)
    mad = medfilt(residual, kernel_size=window_size)
    outlier_flags = residual > threshold * mad
    filtered_data[outlier_flags] = filtered_data[outlier_flags]
    return filtered_data, outlier_flags


##########################################################################
# Keep data with small changes consecutively and filter out
# weight outlier
##########################################################################
def stable_weight_filter(cart_data, tolerance=0.4, max_w=6.5, min_w=0.4):
    """
    Filters the input data to retain only stable weights by removing outliers and
    ensuring small consecutive changes in weight.

    Parameters:
    - cart_data (numpy array): The input data containing weight information.
    - tolerance (float): Maximum allowed change between consecutive weights to be considered stable.
    - max_w (float): Maximum valid weight threshold.
    - min_w (float): Minimum valid weight threshold.

    Returns:
    - stable_data (numpy array): The filtered data containing only stable weights.
    """
    weights = cart_data[:, 7]
    print("Raw weight shape: ", cart_data.shape)
    valid_weight_mask = np.logical_and(weights > min_w, weights < max_w)
    filtered_data = cart_data[valid_weight_mask]

    weights = filtered_data[:, 7]
    delta_weights = np.diff(weights)
    stable_indices = np.where(np.abs(delta_weights) <= tolerance)[0]
    filtered_data = filtered_data[stable_indices]
    med_filtered_data, _ = hampel_filter(filtered_data[:, 7])
    filtered_data[:, 7] = med_filtered_data
    print("Stable weight data: ", filtered_data.shape)

    return filtered_data


def find_optimal_eps(data, min_samples, visualization=False):
    # Calculate distances to the k-th nearest neighbor
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(data)
    distances, indices = neighbors_fit.kneighbors(data)

    # Sort distances in ascending order
    distances = np.sort(distances[:, min_samples - 1])
    if visualization:
        # Create k-distance graph
        plt.plot(range(len(distances)), distances)
        plt.xlabel("Points sorted by distance")
        plt.ylabel(f"Distance to {min_samples}-th nearest neighbor")
        plt.title("K-distance Graph")
        plt.show()

    # Find the elbow point using KneeLocator
    kneedle = KneeLocator(range(len(distances)), distances, S=1.0, curve="convex", direction="increasing")
    elbow = kneedle.knee

    if elbow is not None:
        optimal_eps = distances[elbow]
        if visualization:
            print(f"Optimal eps value: {optimal_eps}")

            # Visualize the elbow point
            plt.plot(range(len(distances)), distances)
            plt.xlabel("Points sorted by distance")
            plt.ylabel(f"Distance to {min_samples}-th nearest neighbor")
            plt.title("K-distance Graph with Elbow Point")
            plt.axvline(x=elbow, color="r", linestyle="--", label=f"Elbow at {optimal_eps:.2f}")
            plt.legend()
            plt.show()

        return optimal_eps
    else:
        print("Could not determine optimal eps value automatically.")
        return None


########################################################################
# Assign tray ids to the dataset. The header of the data is as follows:
# filtered_data_row_occup=["GPS_TOW", "LAT", "LON", "HEIGHT", "ax", "ay", "az",
# "raw_mass", "east", "northing", "x", "y", "row_x", "row_id","row_x_adj","row_id_adj","adj_flag"]


########################################################################
def assign_tray_ids_DBSCAN(cart_data):
    """
    Assigns tray IDs to cart data using the DBSCAN clustering algorithm.

    This function processes cart data by clustering it based on time, mass,
    and y-coordinate values. It removes noisy data points and assigns unique
    tray IDs to the remaining data points.

    Args:
        cart_data (numpy.ndarray): A 2D array where each row represents a data
            point with multiple features. The features include time (column 0),
            mass (column 7), and y-coordinate (column 11), among others.

    Returns:
        tuple:
            - numpy.ndarray: The processed cart data with an additional column
              containing the assigned tray IDs. Rows corresponding to noisy
              data points are removed.
            - int: The number of clusters (tray IDs) identified by DBSCAN.
    """
    cart_data = np.copy(cart_data)
    # shrink time stamps, as it is minor
    ts_weights = np.vstack((cart_data[:, 0] / 10, cart_data[:, 7] * 1000, cart_data[:, 11])).T  # time, mass, yval
    clustering = DBSCAN(eps=3000, min_samples=50).fit(ts_weights)
    # print("duration: ",time.time()-start_time)
    labels = clustering.labels_
    # DBSCAN results
    n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise_ = list(labels).count(-1)
    # delete noisy data for dbscan
    idx_good = np.where(labels != -1)[0]
    cart_data = cart_data[idx_good, :]
    labels = labels[idx_good]

    # append 1 row to the data
    cart_data = np.hstack((cart_data, np.ones((len(cart_data), 1))))
    for idx in set(labels):
        idxs = np.where(labels == idx)
        cart_data[idxs, -1] = idx + 1

    return cart_data, n_clusters_


def polynomial_model(x, *coeffs):
    """
    Evaluate a polynomial at given points using the provided coefficients.

    This function uses NumPy's `polyval` to compute the value of a polynomial
    defined by the coefficients `coeffs` at the points `x`.

    Parameters:
        x (array-like or scalar): The input values where the polynomial is evaluated.
        *coeffs (float): Coefficients of the polynomial, ordered from highest degree
                         to lowest degree.

    Returns:
        numpy.ndarray or scalar: The evaluated polynomial values at the input points `x`.
    """

    return np.polyval(coeffs, x)


def fit_polynomial(x, y, degree):
    poly_features = PolynomialFeatures(degree=degree, include_bias=False)
    x_poly = poly_features.fit_transform(x.reshape(-1, 1))

    model = LinearRegression()
    model.fit(x_poly, y)

    y_pred = model.predict(x_poly)
    score = r2_score(y, y_pred)

    return model, score


########################################################################
# Estimate yield distribution
# Cart_data: ["GPS_TOW", "LAT", "LON", "HEIGHT", "ax", "ay", "az", "raw_mass",
#            "east", "northing", "x", "y", "row_x", "row_id","row_x_adj","row_id_adj","adj_flag","tray_id"]


########################################################################
def visualize_fitted_weight_data(
    ys, weights, filtered_weights, x_hat, y_hat, row_id, delta_weights, tray_id, best_degree, best_score
):
    plt.figure(figsize=(10, 6))
    plt.scatter(ys, weights, color="green", label="Raw Weights")
    plt.scatter(ys, filtered_weights, color="blue", label="Filtered Weights")
    plt.plot(x_hat, y_hat, "r-", label="Polynomial Fit")
    y_min, y_max = plt.ylim()
    # for y_line in range(0, int(y_max), 0.25):
    #     plt.axhline(y=y_line, color="g", linestyle="--", linewidth=1)
    plt.yticks(fontsize=10)
    plt.xticks(fontsize=10)
    plt.grid(True)
    plt.xlabel("Y values (ys)")
    plt.ylabel("Filtered Weights")
    plt.title(f"Row id {row_id} Tray ID {tray_id} - Polynomial Fit, Degree: {best_degree}, Score: {best_score:.4f}")
    plt.legend()
    plt.show()


def estimate_yield_distribution(cart_data, resolution=0.3048, visualization=False):
    """
    Estimates the yield distribution for cart data by fitting polynomial models
    to weight data and calculating delta weights for each row in the dataset.

    Args:
        cart_data (numpy.ndarray): A 2D array containing cart data. The array is
            expected to have specific columns, including tray IDs, row IDs, raw
            mass (weights), and y-values.
        resolution (float, optional): The resolution for calculating delta weights
            along the y-axis. Defaults to 0.3048 (approximately 1 foot).
        visualization (bool, optional): If True, visualizations of the polynomial
            fits and weight distributions will be displayed. Defaults to False.

    Returns:
        tuple: A tuple containing the following:
            - yield_data (numpy.ndarray): A 2D array containing the yield data
              (x-coordinates, y-coordinates, and delta weights).
            - total_weight (float): The total estimated weight across all rows
              and trays.
            - bad_cases (list): A list of rows where the polynomial fit score
              was below the threshold, indicating poor fit.
            - good_cases (list): A list of rows where the polynomial fit score
              was above the threshold, indicating good fit.
            - cleaned_data (numpy.ndarray): A 2D array containing the cleaned
              cart data after processing.
            - yield_data_tray_id (numpy.ndarray): A 2D array containing the yield
              data with tray IDs included.

    Notes:
        - The function fits polynomial models of varying degrees (up to 3) to
          the weight data for each row and selects the best model based on the
          R² score.
        - Rows with insufficient data points (less than 50) are skipped.
        - Delta weights are calculated based on the polynomial predictions, and
          adjustments are made if the total weight exceeds a threshold or the
          fit score is low.
        - Visualization includes scatter plots of the data and the polynomial
          fits, as well as delta weight distributions.

    Example:
        >>> cart_data = np.array([...])  # Load or generate cart data
        >>> yield_data, total_weight, bad_cases, good_cases, cleaned_data, yield_data_tray_id = estimate_yield_distribution(cart_data)
        >>> print(f"Total estimated weight: {total_weight:.2f} KG")
    """
    yield_data = []
    yield_data_tray_id = []
    scores = []
    bad_cases = []
    good_cases = []
    cleaned_data = []

    tray_ids = set(cart_data[:, -1])  # Get unique tray IDs
    row_weight_list = []
    total_weight = []

    for tray_id in tray_ids:
        tray_idxs = np.where(cart_data[:, -1] == tray_id)[0]
        cart_data_tray = cart_data[tray_idxs]
        rows = set(cart_data_tray[:, -3])

        for row_id in rows:
            idxs_row = np.where(cart_data_tray[:, -3] == row_id)[0]
            cart_tray_row = cart_data_tray[idxs_row]

            weights = cart_tray_row[:, 7]  # raw_mass in kg
            ys = cart_tray_row[:, 11]  # y-values

            if len(cleaned_data) < 1:
                cleaned_data = np.copy(cart_tray_row)
            else:
                cleaned_data = np.vstack((cleaned_data, cart_tray_row))

            if len(ys) > 50:  # Ensure we have enough data points
                # filtered_weights = medfilt(weights, kernel_size=5)
                filtered_weights = weights

                # Find best-fit polynomial that achieves a score of more than 0.94
                best_score = 0.00001
                best_degree = 1
                best_model = None
                max_degree = 3  # Increased max_degree to 3 for more flexibility
                for degree in range(1, max_degree + 1):
                    model, score = fit_polynomial(ys, filtered_weights, degree)
                    if score > best_score:
                        best_score = score
                        best_degree = degree
                        best_model = model
                    if score >= 0.94:
                        break

                # Calculate polynomial fit predictions
                if best_model is not None:
                    poly_features = PolynomialFeatures(degree=best_degree, include_bias=False)
                    ys_poly = poly_features.fit_transform(ys.reshape(-1, 1))

                    yhat = best_model.predict(ys_poly)
                    score = r2_score(filtered_weights, yhat)
                    scores.append(score)

                # Check for good or bad cases
                if score < 0.14:

                    bad_cases.append(cart_tray_row)
                    if visualization:
                        print(f"Bad score {score}")
                        plt.figure(figsize=(10, 6))
                        plt.scatter(ys, filtered_weights, color="red", label="Bad Filtered Weights")
                        plt.title(f"Row id {row_id} Tray ID {tray_id} - Polynomial Fit, Score: {score:.4f}")
                        plt.show()
                    # print(f"bad score {score}")
                else:
                    good_cases.append(cart_tray_row)

                    # Calculate delta weights using polynomial model
                    y_min = np.min(ys)
                    y_max = np.max(ys)
                    point_ys = np.arange(y_min, y_max + resolution, resolution)
                    point_xs = np.ones_like(point_ys) * cart_tray_row[0, -4]

                    # Corrected delta weight calculation
                    point_ys_poly = poly_features.transform(point_ys.reshape(-1, 1))
                    predicted_weights = best_model.predict(point_ys_poly)

                    delta_weights = np.abs(np.diff(predicted_weights))

                    # Ensure delta_weights has the same length as point_ys
                    delta_weights = np.pad(delta_weights, (0, 1), mode="edge")

                    if np.sum(delta_weights) > 5.5 or score < 0.8:
                        # Re-run with polynomial degree 1
                        best_degree = 1
                        best_model, best_score = fit_polynomial(ys, filtered_weights, best_degree)

                        # Recalculate predictions and delta weights using degree 1 model
                        poly_features = PolynomialFeatures(degree=1, include_bias=False)
                        point_ys_poly = poly_features.fit_transform(point_ys.reshape(-1, 1))
                        predicted_weights = best_model.predict(point_ys_poly)
                        delta_weights = np.abs(np.diff(predicted_weights))
                        delta_weights = np.pad(delta_weights, (0, 1), mode="edge")

                    total_weight.append(np.sum(delta_weights))
                    if visualization:
                        print(f"Estimated weight {np.sum(delta_weights):0.3f} KG:")
                    row_weight_list.append([row_id, np.sum(delta_weights)])

                    yield_tray_row = np.vstack((point_xs, point_ys, delta_weights))
                    tray_indices = np.ones_like(point_xs) * tray_id
                    yield_tray_row_tray_id = np.vstack((point_xs, point_ys, delta_weights, tray_indices))

                    if len(yield_data) == 0:
                        yield_data = np.copy(yield_tray_row)
                        yield_data_tray_id = np.copy(yield_tray_row_tray_id)
                    else:
                        yield_data = np.hstack((yield_data, yield_tray_row))
                        yield_data_tray_id = np.hstack((yield_data_tray_id, yield_tray_row_tray_id))

                    # Plot polynomial fit
                    x_hat = np.linspace(min(ys), max(ys), 100)
                    x_hat_poly = poly_features.transform(x_hat.reshape(-1, 1))
                    y_hat = best_model.predict(x_hat_poly)

                    if visualization:
                        visualize_fitted_weight_data(
                            ys,
                            weights,
                            filtered_weights,
                            x_hat,
                            y_hat,
                            row_id,
                            delta_weights,
                            tray_id,
                            best_degree,
                            best_score,
                        )

    if len(yield_data) > 0:
        yield_data = yield_data.T
        yield_data_tray_id = yield_data_tray_id.T

    weights_sum = {}
    for row_number, weight in row_weight_list:
        if row_number in weights_sum:
            weights_sum[row_number] += weight
        else:
            weights_sum[row_number] = weight

    print(f"Total weight {np.sum(total_weight):0.3f} KG: trays {round(np.sum(total_weight)/4.25)}")

    return (
        yield_data,
        np.sum(total_weight),
        bad_cases,
        good_cases,
        cleaned_data,
        yield_data_tray_id,
    )
