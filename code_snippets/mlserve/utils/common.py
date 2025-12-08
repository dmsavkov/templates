from dataclasses import replace
import datetime


def get_current_time():
    return datetime.datetime.strftime(datetime.datetime.now(), "%Y-%m-%d_%H-%M-%S")

def print_separation_line():
    print("\n", "-" * 30, "\n")
