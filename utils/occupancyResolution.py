import numpy as np
from shapely.geometry import Polygon
from collections import Counter

# This module contains functions to resolve occupancy conflicts in a parking lot dataset.


# addressing the violation of row occupancy condition
def create_polygon(cart_data):
    y_max = np.max(cart_data[:, 11])
    y_min = np.min(cart_data[:, 11])
    x = cart_data[0, -4]
    vertices = [(x + 0.3, y_min), (x - 0.3, y_min), (x - 0.3, y_max), (x + 0.3, y_max)]
    return Polygon(vertices)


def check_neighbor_occupancy(row=None, y_min=None, y_max=None, row_xs=None, day_data_array=None):
    if row == 0:
        prev_empty = False
    else:
        prev_row = int(row - 1)
        day_data_prev = day_data_array[day_data_array[:, -3] == prev_row]
        prev_empty = not np.any((day_data_prev[:, 11] > y_min + 1.5) & (day_data_prev[:, 11] < y_max - 1.5))
    if row == len(row_xs) - 1:
        next_empty = False
    else:
        next_row = int(row + 1)
        day_data_next = day_data_array[day_data_array[:, -3] == next_row]
        next_empty = not np.any((day_data_next[:, 11] > y_min + 1.5) & (day_data_next[:, 11] < y_max - 1.5))
    return prev_empty, next_empty


def check_row_occupancy(row=None, y_min=None, y_max=None, day_data_array=None):
    day_data_row = day_data_array[day_data_array[:, -3] == row]
    row_empty = not np.any((day_data_row[:, 11] > y_min + 1.5) & (day_data_row[:, 11] < y_max - 1.5))
    return row_empty


def adjust_rows(day_data_array=None, mask_array=None, row_xs=None, adjusted_to=None):
    day_data_array[mask_array, -3] = int(adjusted_to)  # row_id_adj
    day_data_array[mask_array, -4] = row_xs[int(adjusted_to)]  # row_x_adj
    return day_data_array


def resolve_row_occupancy_conflict(cart_row_data, cart_conf_data, cart_row_mask, cart_conf_mask, curr_row, pol_ymin, pol_ymax, day_data_array, row_xs):
    adjusted_rows = cart_conf_data[:, -5][cart_conf_data[:, -2] != 0]
    if len(adjusted_rows) == 0:
        target_row = curr_row
    else:
        target_row = Counter(adjusted_rows).most_common(1)[0][0]

    is_target_full_empty = check_row_occupancy(row=target_row, y_min=np.min(cart_row_data[:, 11]), y_max=np.max(cart_row_data[:, 11]), day_data_array=day_data_array)
    is_target_part_empty = check_row_occupancy(row=target_row, y_min=pol_ymin, y_max=pol_ymax, day_data_array=day_data_array)
    if is_target_full_empty:
        print(f"Target {target_row} is empty")
        day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_row_mask, row_xs=row_xs, adjusted_to=target_row)
    elif is_target_part_empty:
        print(f"Target {target_row} is part empty")
        day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_conf_mask, row_xs=row_xs, adjusted_to=target_row)
    else:
        is_prev_curr_empty, is_next_curr_empty = check_neighbor_occupancy(row=curr_row, y_min=np.min(cart_row_data[:, 11]), y_max=np.max(cart_row_data[:, 11]), row_xs=row_xs, day_data_array=day_data_array)
        is_prev_target_empty, is_next_target_empty = check_neighbor_occupancy(row=target_row, y_min=np.min(cart_row_data[:, 11]), y_max=np.max(cart_row_data[:, 11]), row_xs=row_xs, day_data_array=day_data_array)
        is_prev_curr_part_empty, is_next_curr_part_empty = check_neighbor_occupancy(row=curr_row, y_min=pol_ymin, y_max=pol_ymax, row_xs=row_xs, day_data_array=day_data_array)
        is_prev_target_part_empty, is_next_target_part_empty = check_neighbor_occupancy(row=target_row, y_min=pol_ymin, y_max=pol_ymax, row_xs=row_xs, day_data_array=day_data_array)
        if is_prev_curr_empty:
            print(f"Prev of curr ({curr_row}) -> {curr_row-1} is empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_row_mask, row_xs=row_xs, adjusted_to=curr_row - 1)
        elif is_next_curr_empty:
            print(f"Next of curr ({curr_row}) -> {curr_row+1} is empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_row_mask, row_xs=row_xs, adjusted_to=curr_row + 1)
        elif is_prev_target_empty:
            print(f"Prev of target ({target_row}) -> {target_row-1} is empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_row_mask, row_xs=row_xs, adjusted_to=target_row - 1)
        elif is_next_target_empty:
            print(f"Next of target ({target_row}) -> {target_row+1} is empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_row_mask, row_xs=row_xs, adjusted_to=target_row + 1)
        elif is_prev_curr_part_empty:
            print(f"Prev of curr ({curr_row}) -> {curr_row-1} is part empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_conf_mask, row_xs=row_xs, adjusted_to=curr_row - 1)
        elif is_next_curr_part_empty:
            print(f"Next of curr ({curr_row}) -> {curr_row+1} is part empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_conf_mask, row_xs=row_xs, adjusted_to=curr_row + 1)
        elif is_prev_target_part_empty:
            print(f"Prev of target ({target_row}) -> {target_row-1} is part empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_conf_mask, row_xs=row_xs, adjusted_to=target_row - 1)
        elif is_next_target_part_empty:
            print(f"Next of target ({target_row}) -> {target_row+1} is part empty")
            day_data_array = adjust_rows(day_data_array=day_data_array, mask_array=cart_conf_mask, row_xs=row_xs, adjusted_to=target_row + 1)
        else:
            print("COULD NOT RESOLVE CONFLICT!! NO EMPTY ROWS FOUND!!")
    return day_data_array
