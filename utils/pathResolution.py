import numpy as np
from scipy.signal import find_peaks, medfilt
from matplotlib import pyplot as plt


def find_consecutive_sequences(lst):
    two_consecutive = []
    three_consecutive = []

    lst = sorted(lst)
    # Identify three consecutive values
    for i in range(len(lst) - 2):
        if lst[i] + 1 == lst[i + 1] and lst[i + 1] + 1 == lst[i + 2]:
            three_consecutive.append((lst[i], lst[i + 1], lst[i + 2]))

    # Identify two consecutive values, excluding those in three consecutive sequences
    three_consecutive_set = set()
    for seq in three_consecutive:
        three_consecutive_set.add((seq[0], seq[1]))
        three_consecutive_set.add((seq[1], seq[2]))

    for i in range(len(lst) - 1):
        if lst[i] + 1 == lst[i + 1] or lst[i] + 2 == lst[i + 1]:  # sometime data was too much noisy. Jumped by 2
            if (lst[i], lst[i + 1]) not in three_consecutive_set:
                two_consecutive.append((lst[i], lst[i + 1]))

    return two_consecutive, three_consecutive


def find_consecutive_sequences_old(lst):
    two_consecutive = []
    three_consecutive = []

    lst = sorted(lst)
    # Identify three consecutive values
    for i in range(len(lst) - 2):
        if lst[i] + 1 == lst[i + 1] and lst[i + 1] + 1 == lst[i + 2]:
            three_consecutive.append((lst[i], lst[i + 1], lst[i + 2]))

    # Identify two consecutive values, excluding those in three consecutive sequences
    three_consecutive_set = set()
    for seq in three_consecutive:
        three_consecutive_set.add((seq[0], seq[1]))
        three_consecutive_set.add((seq[1], seq[2]))

    for i in range(len(lst) - 1):
        if lst[i] + 1 == lst[i + 1]:
            if (lst[i], lst[i + 1]) not in three_consecutive_set:
                two_consecutive.append((lst[i], lst[i + 1]))

    return two_consecutive, three_consecutive


def find_majority_data_row(*cart_data):
    # determine longest array
    probable_row = max(cart_data, key=lambda x: x.shape[0])
    return probable_row


def hampel_filter(data, window_size, threshold):
    """
    Apply the Hampel filter to 1D data using scipy's medfilt function.
    """
    filtered_data = medfilt(data, kernel_size=window_size)
    residual = np.abs(data - filtered_data)
    mad = medfilt(residual, kernel_size=window_size)
    outlier_flags = residual > threshold * mad
    filtered_data[outlier_flags] = filtered_data[outlier_flags]
    return filtered_data, outlier_flags


def merge_no_consecutive_peaks_and_valleys(peaks, valleys):
    """
    Merges two lists of peaks and valleys into a single list, ensuring that no consecutive
    elements in the result are of the same type (i.e., no consecutive peaks or valleys).
    Args:
        peaks (list): A list of peak values sorted in ascending order.
        valleys (list): A list of valley values sorted in ascending order.

    Returns:
        list: A merged list of peaks and valleys, sorted in ascending order, with no
              consecutive peaks or valleys.
    """
    result = []
    peak_index = len(peaks) - 1
    valley_index = len(valleys) - 1
    last_added = None

    while peak_index >= 0 or valley_index >= 0:
        if peak_index >= 0 and (valley_index < 0 or peaks[peak_index] > valleys[valley_index]):
            if last_added != "peak":
                result.append(peaks[peak_index])
                last_added = "peak"
            peak_index -= 1
        elif valley_index >= 0:
            if last_added != "valley":
                result.append(valleys[valley_index])
                last_added = "valley"
            valley_index -= 1

    result.reverse()
    return result


def filter_out_consequetive_indices(y_vals, merged_peaks_vals, threshold=3.0):
    """
    Filters out consecutive indices from a list of peak indices based on a threshold
    difference in corresponding y-values.

    Args:
        y_vals (array-like): A sequence of y-values corresponding to the data points.
        merged_peaks_vals (array-like): A sequence of indices representing peaks in the data.
        threshold (float, optional): The minimum difference in y-values required to retain
                                      consecutive indices. Defaults to 3.0.

    Returns:
        list: A filtered list of indices from `merged_peaks_vals` where the difference
              in y-values between consecutive indices is greater than or equal to the
              specified threshold.
    """
    merged_peaks_vals = np.array(merged_peaks_vals)  # Ensure it's a NumPy array
    diffs = abs(np.diff(y_vals[merged_peaks_vals])) >= threshold
    mask = np.insert(diffs, 0, True)  # Always keep the first index
    return list(merged_peaks_vals[mask])  # Use the boolean mask on merged_peaks_vals


def compute_direction(y_j, y_i):
    return 1 if y_j - y_i >= 0 else -1


def adjust_peak_valley_indices(y_vals, peaks, valleys, filter_size):
    """
    Adjusts the indices of peaks and valleys in a given dataset based on proximity
    to critical points and a specified filter size.

    Parameters:
    -----------
    y_vals : list or numpy.ndarray
        The array of y-values representing the dataset.
    peaks : list or numpy.ndarray
        The initial indices of the peaks in the dataset.
    valleys : list or numpy.ndarray
        The initial indices of the valleys in the dataset.
    filter_size : int
        The threshold distance within which peaks or valleys are adjusted
        to critical points.

    Returns:
    --------
    tuple
        A tuple containing two lists:
        - Adjusted indices of peaks (unique and sorted).
        - Adjusted indices of valleys (unique and sorted).

    Notes:
    ------
    - Peaks are adjusted to the start, end, or maximum index if they are within
      the filter size of these critical points.
    - Valleys are adjusted to the minimum index if they are within the filter size
      of this critical point.
    """
    # Convert lists to arrays
    filter_size = filter_size + 100
    peaks, valleys = np.array(peaks), np.array(valleys)

    # Find critical points
    max_idx = np.argmax(y_vals)  # Index of max y_vals
    min_idx = np.argmin(y_vals)  # Index of min y_vals
    start_idx, end_idx = 0, len(y_vals) - 1  # First and last index

    # Adjust peaks
    for i in range(len(peaks)):

        if abs(peaks[i] - start_idx) <= filter_size:
            peaks[i] = start_idx
        elif abs(peaks[i] - end_idx) <= filter_size:
            peaks[i] = end_idx
        elif abs(peaks[i] - max_idx) <= filter_size:
            peaks[i] = max_idx

    # Adjust valleys
    for i in range(len(valleys)):
        if abs(valleys[i] - min_idx) <= filter_size:
            valleys[i] = min_idx

    return np.unique(peaks).tolist(), np.unique(valleys).tolist()


def compute_picker_movement(timestamps, y_vals, peaks, valleys, filter_size):
    """
    Computes the movement direction of a picker based on timestamps, y-values, peaks, and valleys.

    This function analyzes the movement of a picker by identifying peaks and valleys in the y-values
    and determining the direction of travel between these points. It handles various cases based on
    the number of peaks and valleys detected.

    Args:
        timestamps (list or np.ndarray): The timestamps corresponding to the y-values.
        y_vals (list or np.ndarray): The y-values representing the picker's movement over time.
        peaks (list or np.ndarray): Indices of detected peaks in the y-values.
        valleys (list or np.ndarray): Indices of detected valleys in the y-values.
        filter_size (int): The size of the filter used to adjust peaks and valleys.

    Returns:
        tuple: A tuple containing:
            - peaks (np.ndarray): Adjusted indices of peaks.
            - valleys (np.ndarray): Adjusted indices of valleys.
            - travel_dir (list): A list of movement directions for each segment of the y-values.

    Notes:
        - The function handles multiple cases:
            1. No peaks or valleys: Single-direction movement.
            2. One peak and one valley: Movement between the peak and valley.
            3. One peak and no valley: Movement from the start to the peak and beyond.
            4. Two peaks with one valley in between: Movement across the peaks and valley.
            5. More than two peaks or valleys: Merges and filters peaks and valleys to compute movement.

    """
    # Adjust peaks and valleys based on filter size proximity to key points
    peaks, valleys = adjust_peak_valley_indices(y_vals, peaks, valleys, filter_size)
    peaks, valleys = np.array(peaks), np.array(valleys)

    # **Case 1: No peaks or valleys → Single-direction movement**
    if peaks.size == 0 and valleys.size == 0 or peaks.size == 0 and valleys.size == 1:
        return peaks, valleys, [compute_direction(y_vals[-1], y_vals[0])] * len(y_vals)

    # **Case 2: One peak, one valley**
    if peaks.size == 1 and valleys.size == 1:
        peak, valley = peaks[0], valleys[0]
        if peak < valley:
            return (
                peaks,
                valleys,
                [compute_direction(y_vals[peak], y_vals[0])] * peak
                + [compute_direction(y_vals[valley], y_vals[peak])] * (valley - peak)
                + [compute_direction(y_vals[-1], y_vals[valley])] * (len(y_vals) - valley),
            )
        else:
            return (
                peaks,
                valleys,
                [compute_direction(y_vals[valley], y_vals[0])] * valley
                + [compute_direction(y_vals[peak], y_vals[valley])] * (peak - valley)
                + [compute_direction(y_vals[-1], y_vals[peak])] * (len(y_vals) - peak),
            )

    # **Case 3: One peak, no valley**
    if peaks.size == 1:
        peak = peaks[0]
        return (
            peaks,
            valleys,
            [compute_direction(y_vals[peak], y_vals[0])] * peak
            + [compute_direction(y_vals[-1], y_vals[peak])] * (len(y_vals) - peak),
        )

    # **Case 4: Two peaks, one valley in between**
    if peaks.size == 2 and valleys.size == 1:
        if peaks[0] < valleys[0] < peaks[1]:
            peaks = sorted(peaks.tolist())
            valley = valleys[0]
            return (
                peaks,
                valleys,
                [compute_direction(y_vals[peaks[0]], y_vals[0])] * peaks[0]
                + [compute_direction(y_vals[valley], y_vals[peaks[0]])] * (valley - peaks[0])
                + [compute_direction(y_vals[peaks[1]], y_vals[valley])] * (peaks[1] - valley)
                + [compute_direction(y_vals[-1], y_vals[peaks[1]])] * (len(y_vals) - peaks[1]),
            )
        else:
            merged_peaks_vals = merge_no_consecutive_peaks_and_valleys(peaks.tolist(), valleys.tolist())
            peaks, valleys = [merged_peaks_vals[0]], [merged_peaks_vals[1]]
            return compute_picker_movement(timestamps, y_vals, peaks, valleys, filter_size)

    # **Case 5: More than 2 peaks or 2+ valleys**
    if peaks.size > 2 or valleys.size >= 2:
        merged_peaks_vals = merge_no_consecutive_peaks_and_valleys(peaks.tolist(), valleys.tolist())
        merged_peaks_vals = filter_out_consequetive_indices(y_vals, merged_peaks_vals)
        merged_peaks_vals = [0] + merged_peaks_vals + [len(y_vals) - 1]
        merged_peaks_vals = sorted(merged_peaks_vals)

        travel_dir = []
        for i in range(len(merged_peaks_vals) - 1):
            travel_dir += [compute_direction(y_vals[merged_peaks_vals[i + 1]], y_vals[merged_peaks_vals[i]])] * (
                merged_peaks_vals[i + 1] - merged_peaks_vals[i]
            )

        travel_dir.append(travel_dir[-1])
        return peaks, valleys, travel_dir


def display_peaks_valleys_directions(cart_data, travel_dir, peak_idxs=None, valley_idxs=None):
    timestamps = cart_data[:, 0]
    y_vals = cart_data[:, -3]
    row_ids = cart_data[:, -2]

    plt.subplot(2, 1, 1)
    # Plot main data
    plt.scatter(timestamps, y_vals, color="blue", s=100, label="Data Points")

    # Highlight peaks and valleys
    if peak_idxs and valley_idxs:
        plt.scatter(timestamps[peak_idxs], y_vals[peak_idxs], color="purple", s=500, label="Peaks")
        plt.scatter(
            timestamps[valley_idxs],
            y_vals[valley_idxs],
            color="green",
            s=500,
            label="Valleys",
        )
    # Labels and titles
    plt.ylabel("y_valalue", fontsize=50)
    plt.xticks(fontsize=50)
    plt.yticks(fontsize=50)
    plt.legend(fontsize=30)  # Add legend for clarity

    plt.subplot(2, 1, 2)
    plt.scatter(timestamps, travel_dir, color="magenta", s=50, label="Travel Direction")
    # plt.plot(timestamps, travel_dir, linewidth=2, color="black", label="Travel Direction")
    plt.xticks(fontsize=50)
    plt.yticks(fontsize=50)
    plt.ylabel("direction 1 or -1", fontsize=50)
    plt.xlabel("Timestamps", fontsize=50)
    plt.show()


def estimate_travel_direction_minor(cart_data):
    """
    Estimates the travel direction of a cart based on its y-coordinate values
    and time intervals. The function determines whether the cart is moving
    forward (1) or backward (-1) for each data point in the input.

    Args:
        cart_data (numpy.ndarray): A 2D array where each row represents a
            data point. The first column contains time values, and the
            third-to-last column contains y-coordinate values.

    Returns:
        list: A list of integers (1 or -1) representing the travel direction
        for each data point in the input.
    """
    travel_dir = []
    if len(cart_data) == 0:
        return travel_dir

    time_diff = np.diff(cart_data[:, 0])
    time_diff = np.concatenate((time_diff, [time_diff[-1]]))
    y_val = cart_data[:, -3]
    # Find indices where values are greater than 60000

    indices = np.where(time_diff > 500)[0]  # if the difference is more than 1 minute interval then compute them seprarately

    if len(indices) == 0:
        dir = y_val[-1] - y_val[0]
        travel_dir = [1 if dir >= 0 else -1] * len(y_val)
        return travel_dir

    # Find start and end indices of sections where the condition is met

    for i, index in enumerate(indices):
        # print(f"i = {i}, index {index}")
        if i == 0:
            dir = y_val[index - 1] - y_val[0]
            computed_dir = [1 if dir >= 0 else -1] * index
            travel_dir.extend(computed_dir)
        else:
            dir = y_val[index - 1] - y_val[indices[i - 1]]
            computed_dir = [1 if dir >= 0 else -1] * (index - indices[i - 1])
            travel_dir.extend(computed_dir)
        # print(travel_dir)

    # fillup points after the last jump
    dir = y_val[-1] - y_val[indices[-1]]
    computed_dir = [1 if dir >= 0 else -1] * (len(y_val) - indices[-1])
    travel_dir.extend(computed_dir)
    assert len(travel_dir) == len(cart_data)
    return travel_dir


def replace_minor_dir_change(travel_dir):
    travel_dir = np.array(travel_dir)
    unique_values, counts = np.unique(travel_dir, return_counts=True)
    most_frequent = unique_values[np.argmax(counts)]

    # Consider values with count < 10 as infrequent
    infrequent_mask = np.isin(travel_dir, unique_values[counts < 50])

    # Replace infrequent values with the most frequent value
    travel_dir[infrequent_mask] = most_frequent

    return travel_dir


def estimate_travel_direction(cart_data, filter_size=None, threshold=None, display_results=False):
    """
    Estimates the travel direction of a cart based on its movement data.

    Args:
        cart_data (numpy.ndarray): A 2D array where each row represents a data point
            with time and positional information. The first column is expected to
            contain timestamps, and the third-to-last column contains the y-axis values.
        filter_size (int, optional): The window size for the Hampel filter used to
            smooth the y-axis values. Defaults to None.
        threshold (float, optional): The threshold for the Hampel filter to identify
            outliers. Defaults to None.
        display_results (bool, optional): If True, visualizes the peaks, valleys,
            and travel directions. Defaults to False.

    Returns:
        numpy.ndarray: An array representing the estimated travel direction for each
        data point in the input dataset.

    Notes:
        - For datasets with few points, a minor travel direction estimation
          method is used, which may be less robust but suitable for smaller datasets.
        - For larger datasets, peaks and valleys are detected after applying a Hampel
          filter to smooth the data, and the travel direction is computed accordingly.
    """

    if (
        len(cart_data) < 2000
    ):  # We want to use robust peak and valley algrothms for large data. But for small data smoothing makes it tough to find peaks and valleys
        # print("using minor travel direction estimation")
        travel_dir = estimate_travel_direction_minor(cart_data)
        travel_dir = replace_minor_dir_change(travel_dir)
        # print(np.unique(travel_dir))
        if display_results:
            display_peaks_valleys_directions(cart_data, travel_dir)
        return np.array(travel_dir)

    # print("using peak valley pair")
    timestamps = cart_data[:, 0]
    y_vals = cart_data[:, -3]
    filtered_y, _ = hampel_filter(y_vals, window_size=filter_size, threshold=threshold)

    peaks, _ = find_peaks(filtered_y)
    valleys, _ = find_peaks(-filtered_y)
    # print(f"peaks {len(peaks)} valleys {len(valleys)}")
    peak_new, valley_new, travel_dir = compute_picker_movement(timestamps, y_vals, peaks, valleys, filter_size)
    if display_results:
        display_peaks_valleys_directions(cart_data, travel_dir, list(peak_new), list(valley_new))

    travel_dir = replace_minor_dir_change(travel_dir)
    return travel_dir


def check_cart_directions(rc, rn, dir_curr, dir_next, loc_curr, loc_next, ys_curr, ys_next):
    """
    Checks the validity of cart directions and switching patterns between two rows.

    Args:
        rc (int): Current row index.
        rn (int): Next row index.
        dir_curr (numpy.ndarray): Array of directions for the current row (-1 or 1).
        dir_next (numpy.ndarray): Array of directions for the next row (-1 or 1).
        loc_curr (numpy.ndarray): Array of locations for the current row.
        loc_next (numpy.ndarray): Array of locations for the next row.
        ys_curr (numpy.ndarray): Array of y-coordinates for the current row.
        ys_next (numpy.ndarray): Array of y-coordinates for the next row.

    Returns:
        tuple: A tuple containing:
            - bool: True if the directions and switching patterns are valid, False otherwise.
            - str: A message describing the result of the check.
            - dict: Additional information about the rows, switches, and directions.
                - "r" (list): List of all rows
                - "s" (list): List of invalid row/s
                - "d" (list): Destination row

    Notes:
        - The function checks for switching behavior, consistency after switching,
          valid switching positions, and adherence to valid switching patterns.
        - If no switching is detected, it verifies whether the carts are traveling
          in the same or different directions.
        - Valid switching positions are determined based on proximity to the start
          or end of the row (within 10 meters).
        - Predefined valid switching patterns are used to ensure proper transitions
          between rows.
    """

    def is_switching(direction):
        return np.any(direction[:-1] != direction[1:])

    def is_consistent_after_switch(direction):
        switch_index = np.where(direction[:-1] != direction[1:])[0]
        if len(switch_index) == 0:
            return True
        return np.all(direction[switch_index[0] + 1 :] == direction[switch_index[0] + 1])

    def is_valid_switch_position(direction, location, ys):
        if len(direction) < 2:
            return True  # Not enough elements to determine a switch

        switch_index = np.where(direction[:-1] != direction[1:])[0]
        if len(switch_index) == 0:
            return True  # No switch detected

        # switch_location = location[switch_index[0]]

        if direction[0] == -1:  # Starting with -1
            return (
                np.abs(location[0] - ys[-1]) <= 10
            )  # in most of the cases it did not matter . Very rare case we saw direction changed within a row
        elif direction[0] == 1:  # Starting with 1
            return np.abs(location[0] - ys[0]) <= 10

        return False  # Invalid starting direction

    # Check if at least one cart is switching
    if not (is_switching(dir_curr) or is_switching(dir_next)):
        if np.unique(dir_curr) != np.unique(dir_next):
            return True, "No switching but travelling in different directions", {}
        return (
            False,
            "No switching but travelling in same direction. Adjust to majority travel row!!",
            {"r": [rc, rn], "s": [], "d": []},
        )  # If no switching detected need to check if they are travelling in different direction

    # Check if directions are consistent after switching
    if not (is_consistent_after_switch(dir_curr) and is_consistent_after_switch(dir_next)):
        return (
            False,
            "Switching rows more than once. Adjust to majority travel row!!",
            {"r": [rc, rn], "s": [], "d": []},
        )  # It is switching more than once

    # Check if switching positions are valid
    curr_valid = is_valid_switch_position(dir_curr, loc_curr, ys_curr)
    next_valid = is_valid_switch_position(dir_next, loc_next, ys_next)

    if not (curr_valid and next_valid):
        return (
            False,
            "Warning not switching within 10m of row start or end",
            {"r": [rc, rn], "s": [], "d": []},
        )  # If not valid switching position

    # Check for valid switching patterns
    valid_patterns = [
        (lambda x: np.all(x == -1), lambda x: x[0] == -1 and x[-1] == 1),
        (lambda x: x[0] == -1 and x[-1] == 1, lambda x: np.all(x == -1)),
        (lambda x: x[0] == 1 and x[-1] == -1, lambda x: np.all(x == 1)),
        (lambda x: np.all(x == 1), lambda x: x[0] == 1 and x[-1] == -1),
        (lambda x: x[0] == 1 and x[-1] == -1, lambda x: x[0] == -1 and x[-1] == 1),
        (lambda x: x[0] == -1 and x[-1] == 1, lambda x: x[0] == 1 and x[-1] == -1),
    ]

    if any(curr_pattern(dir_curr) and next_pattern(dir_next) for curr_pattern, next_pattern in valid_patterns):
        return True, "No conflict detected", {}

    return False, "Failed on pattern check. Adjust to majority travel row!!", {"r": [rc, rn], "s": [], "d": []}


def compute_row_pair_validity(cart_data, rc, rm, rn, row_pairs):
    """
    Determines the validity of row pairs based on their travel direction and resolves conflicts.

    Args:
        cart_data (numpy.ndarray): A 2D array containing cart data, where the last column represents row identifiers.
        rc (int): Identifier for the first row.
        rm (int): Identifier for the second row.
        rn (int): Identifier for the third row.
        row_pairs (list): A list of tuples

    Returns:
        tuple: A tuple containing:
            - bool: True if all rows are valid, False otherwise.
            - str: A message describing the validity or conflict resolution.
            - dict: A dictionary with keys:
                - "r" (list): List of all rows
                - "s" (list): List of invalid row/s
                - "d" (list): Destination row

    Notes:
        - If all three rows are valid, the function returns True with a success message.
        - If two rows are valid, the function identifies the conflict with the third row.
        - If only one row is valid, the function attempts to resolve the conflict by determining the majority travel row.
        - If no rows are valid, the function suggests adjusting to the majority travel row.
    """
    valid_pairs = [[pair, status_dict] for valid, _, pair, status_dict in row_pairs if valid]
    invalid_pairs = [[pair, status_dict] for valid, _, pair, status_dict in row_pairs if not valid]

    if len(valid_pairs) == 3:
        # All three rows are travelling in the same direction
        return True, "All three rows are valid.", {}
    elif len(valid_pairs) == 2:
        # Two rows are valid, determine which row the third can be associated with
        return (
            False,
            f"Valid pairs {valid_pairs[0][0]},{valid_pairs[1][0]} Conflict between rows {invalid_pairs[0][0]}.",
            invalid_pairs[0][1],
        )  # status_dict
    elif len(valid_pairs) == 1:
        # Only one pair is valid
        valid_pair = valid_pairs[0][0]
        valid_row = list(set([rc, rm, rn]) - set(invalid_pairs[0][0]) - set(invalid_pairs[1][0]))
        if not valid_row:
            return (
                False,
                f"Valid pair: {valid_pairs[0][0]} invalid pairs {invalid_pairs[0][0]},{invalid_pairs[1][0]}.All three in conflict. Adjust to majority travel row!!",
                {"r": [rc, rm, rn], "s": [], "d": []},
            )
        invalid_row = list(set([rc, rm, rn]) - set(valid_pair))[0]

        v1, len_v1 = valid_pair[0][0], len(np.where(cart_data[:, -1] == int(valid_pair[0][0]))[0])
        v2, len_v2 = valid_pair[0][1], len(np.where(cart_data[:, -1] == int(valid_pair[0][1]))[0])
        valid_row = v1 if len_v1 >= len_v2 else v2

        return (
            False,
            f"Valid pair: {valid_pairs[0][0]} invalid pairs {invalid_pairs[0][0]},{invalid_pairs[1][0]}.",
            {"r": [rc, rm, rn], "s": [invalid_row], "d": [valid_row]},
        )  # status_dict
    else:
        # No valid pairs
        return (
            False,
            "All three rows are in conflict. Adjust to majority travel row!!",
            {"r": [rc, rm, rn], "s": [], "d": []},
        )


def check_complete_time_overlap(rc, rn, data_curr, data_next):
    t1_s, t1_e = data_curr[0, 0], data_curr[-1, 0]
    t2_s, t2_e = data_next[0, 0], data_next[-1, 0]
    if t1_s <= t2_s and t1_e >= t2_e:
        return rc
    elif t2_s <= t1_s and t2_e >= t1_e:
        return rn
    else:
        return None


def check_cart_y_coverage_two_rows(rc, rn, cart_data, row_ys):
    rows = [rc, rn]
    row_covered = []
    for row in rows:
        idx = np.where(cart_data[:, -1] == int(row))[0]
        y_s, row_length = cart_data[idx, 11], row_ys[row][-1] - row_ys[row][0]
        y_length_cart = np.max(y_s) - np.min(y_s)
        if y_length_cart > 0.75 * row_length:
            row_covered.append(row)
    return row_covered


def check_complete_y_overlap(rc, rn, data_curr, data_next):
    y1_s, y1_e = data_curr[:, 11].min(), data_curr[:, 11].max()
    y2_s, y2_e = data_next[:, 11].min(), data_next[:, 11].max()
    if y1_s <= y2_s and y1_e >= y2_e:
        return rc
    elif y2_s <= y1_s and y2_e >= y1_e:
        return rn
    else:
        return None


def process_two_rows(rc, rn, cart_data, row_ys, show_directons=False):
    """
    Processes and validates data for two rows of cart travel data.

    This function checks for conflicts and inconsistencies in the travel data
    of two rows (rc and rn) based on various criteria such as data size, time
    overlap, y-coordinate overlap, and travel direction. It returns the validity
    status, a message describing the result, and a dictionary with additional
    information.

    Args:
        rc (int): The identifier for the current row.
        rn (int): The identifier for the next row.
        cart_data (numpy.ndarray): A 2D array containing cart travel data. The last column
            is assumed to contain row identifiers.
        row_ys (numpy.ndarray): A 2D array containing y-coordinate boundaries for each row.
        show_directons (bool, optional): If True, displays plots of travel directions
            for debugging purposes. Defaults to False.

    Returns:
        tuple:
            - validity_status (bool): True if the data is valid, False otherwise.
            - message (str): A descriptive message about the validation result.
            - status_dict (dict): A dictionary containing additional information about
              the validation result. Keys include:
                - "r" (list): List of all rows
                - "s" (list): List of invalid row/s
                - "d" (list): Destination row

    Notes:
        - The function performs the following checks:
            1. Ensures sufficient data points are available for both rows.
            2. Checks for complete time overlap between the two rows.
            3. Checks for complete y-coordinate overlap between the two rows.
            4. Verifies if the cart covers only one row instead of multiple rows.
            5. Estimates and validates travel directions for both rows.
        - If `show_directons` is True, plots are displayed to visualize the travel
          directions and row data.
    """
    idx_curr = np.where(cart_data[:, -1] == int(rc))[0]
    idx_next = np.where(cart_data[:, -1] == int(rn))[0]
    data_curr = cart_data[idx_curr]
    data_next = cart_data[idx_next]

    if len(data_curr) < 200 or len(data_next) < 200:
        return True, "Data is too small to justify conflict", {}

    # check if carts is completely covering a single row. In that case data should not be present in neighboring row
    dest_row = check_complete_time_overlap(rc, rn, data_curr, data_next)
    if dest_row:
        return (
            False,
            f"Row {rc} and Row {rn} have complete time overlap. Adjust to majority travel row {dest_row} !!",
            {"r": [rc, rn], "s": [], "d": [dest_row]},
        )

    dest_row = check_complete_y_overlap(rc, rn, data_curr, data_next)
    if dest_row:
        return (
            False,
            f"Row {rc} and Row {rn} have complete y overlap. Adjust to majority travel row {dest_row} !!",
            {"r": [rc, rn], "s": [], "d": [dest_row]},
        )

    row_covered = check_cart_y_coverage_two_rows(rc, rn, cart_data, row_ys)
    if len(row_covered) == 1:
        return (
            False,
            f"Cart covered only one row. Not 3. Adjust to majority travel row!!",
            {"r": [rc, rn], "s": [], "d": [row_covered[0]]},
        )

    dir_curr = estimate_travel_direction(data_curr, filter_size=701, threshold=2, display_results=show_directons)
    dir_next = estimate_travel_direction(data_next, filter_size=701, threshold=2, display_results=show_directons)
    if show_directons:
        plt.subplot(2, 1, 1)
        plt.plot(data_curr[:, 0], data_curr[:, -1], linewidth=5)
        plt.plot(data_next[:, 0], data_next[:, -1], linewidth=5)
        plt.xticks(fontsize=50)
        plt.yticks(fontsize=50)
        plt.subplot(2, 1, 2)
        plt.plot(data_curr[:, 0], dir_curr, linewidth=5)
        plt.plot(data_next[:, 0], dir_next, linewidth=5)
        plt.xticks(fontsize=50)
        plt.yticks(fontsize=50)
        plt.show()
    validity_status, message, status_dict = check_cart_directions(
        rc, rn, dir_curr, dir_next, data_curr[:, 11], data_next[:, 11], row_ys[int(rc), :], row_ys[int(rn), :]
    )

    return validity_status, message, status_dict


def check_cart_y_coverage(rc, rm, rn, cart_data, row_ys):
    three_rows = [rc, rm, rn]
    row_covered = []
    for row in three_rows:
        idx = np.where(cart_data[:, -1] == int(row))[0]
        y_s, row_length = cart_data[idx, 11], row_ys[row][-1] - row_ys[row][0]
        y_length_cart = np.max(y_s) - np.min(y_s)
        if y_length_cart > 0.75 * row_length:
            row_covered.append(row)
    return row_covered


def process_three_rows(rc, rm, rn, cart_data, row_ys, show_directons=False):
    """
    Processes three rows to determine their validity based on cart data and row coverage.

    Args:
        rc (int): Identifier for the first row.
        rm (int): Identifier for the middle row.
        rn (int): Identifier for the last row.
        cart_data (list): Data representing the cart's position and coverage.
        row_ys (list): List of y-coordinates corresponding to the rows.
        show_directons (bool, optional): Flag to indicate whether to display directions. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - validity_status (bool): Indicates whether the three rows are valid.
            - message (str): A message describing the result or any issues encountered.
            - status_dict (dict): A dictionary containing details about the rows and their statuses.
                - "r" (list): List of all rows
                - "s" (list): List of invalid row/s
                - "d" (list): Destination row
    """
    pairs = [(rc, rm), (rm, rn), (rc, rn)]
    results = []

    # Check if any row is completely covered by single cart
    row_covered = check_cart_y_coverage(rc, rm, rn, cart_data, row_ys)
    if len(row_covered) == 1:
        return (
            False,
            f"Cart covered only one row. Not 3. Adjust to majority travel row!!",
            {"r": [rc, rm, rn], "s": [], "d": [row_covered[0]]},
        )

    for pair in pairs:
        valid, message, status_dict = process_two_rows(pair[0], pair[1], cart_data, row_ys, show_directons=show_directons)
        results.append((valid, message, pair, status_dict))

    validity_status, message, status_dict = compute_row_pair_validity(cart_data, rc, rm, rn, results)
    return validity_status, message, status_dict
