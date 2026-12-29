"""Wrapping for hard-tier tasks (tasks/hard_tier.py): the candidate's code is run with
LeetCode's usual imports and a plain entry function that calls the method or function
the task names. Shared by task building and by the referee, so both run the same module."""
ENTRY = "__raman_entry__"
PRELUDE = ("from typing import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\n"
           "from itertools import *\nfrom functools import *\nfrom math import *\n"
           "import math, collections, heapq, bisect, itertools, functools, string, re, operator\n")


def harness(code, method, arity, function=None):
    params = ", ".join(f"a{i}" for i in range(arity))
    call = f"{function}({params})" if function else f"Solution().{method}({params})"
    return f"{PRELUDE}\n{code}\n\n\ndef {ENTRY}({params}):\n    return {call}\n"
