from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import os


def train_ppo1():
    pass


def train_ppo2():
    pass


def train_pposb():
    pass


def get_current_datetime_formatted():
    """
    Get the current datetime formatted as a string in YYYYMMDDHHMMSS format.

    Returns:
    str: Formatted datetime string (e.g., '20240701153000' for July 1, 2024, 15:30:00)
    """
    now = datetime.now()
    return now.strftime("%Y%m%d%H%M%S")

def calculate_time_difference(start_time, end_time):
    """
    Calculate the difference between two formatted datetime strings in seconds.

    Args:
    start_time (str): Start time in YYYYMMDDHHMMSS format.
    end_time (str): End time in YYYYMMDDHHMMSS format.

    Returns:
    int: Difference between the two times in seconds.
    """
    # Convert the datetime strings back to datetime objects
    start_dt = datetime.strptime(start_time, "%Y%m%d%H%M%S")
    end_dt = datetime.strptime(end_time, "%Y%m%d%H%M%S")
    
    # Calculate the difference
    difference = end_dt - start_dt
    
    # Convert the difference to seconds
    total_seconds = difference.total_seconds()
    return int(total_seconds)


def plot_learning_curve(x, scores, figure_file):
    """
    Plot the learning curve based on the scores over time and save it to a file.

    Parameters:
    x (list or numpy array): X-axis values (e.g., episode numbers, time steps).
    scores (list or numpy array): Scores or rewards achieved during learning.
    figure_file (str): File path where the figure will be saved.

    Returns:
    None
    """
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i - 100) : (i + 1)])
    plt.plot(x, running_avg)
    plt.title("Running average of previous 100 scores")
    plt.savefig(figure_file)
