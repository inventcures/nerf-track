"""Six multi-step exact-answer mathematical and logical reasoning probes."""

from __future__ import annotations

from nerf_track.suite.models import TaskSpec

REASONING_SYSTEM_PROMPT = (
    "Solve the problem carefully. On the final line of your response output exactly: "
    "FINAL_ANSWER: <value> with no extra punctuation or units."
)

REASONING_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="reason_crt_schedule",
        suite="reasoning",
        title="Chinese Remainder Schedule",
        prompt=(
            "Find the smallest positive integer x such that:\n"
            "- x mod 7 = 3\n"
            "- x mod 11 = 4\n"
            "- x mod 13 = 5\n"
            "Output FINAL_ANSWER: <integer>."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "213"},
        profiles=("solo_lean", "quick", "daily", "full"),
    ),
    TaskSpec(
        task_id="reason_inclusion_exclusion",
        suite="reasoning",
        title="3-Set Inclusion-Exclusion",
        prompt=(
            "How many integers from 1 to 1000 inclusive are divisible by NONE of 3, 5, or 7? "
            "Output FINAL_ANSWER: <integer>."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "457"},
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="reason_fsm_50step",
        suite="reasoning",
        title="50-Step Modular FSM Trace",
        prompt=(
            "Start with state s = 0. For step t = 1, 2, ..., 50 sequentially:\n"
            "- If t is divisible by 3: s = (2*s + 5) mod 97\n"
            "- Else if t is even: s = (s + 3*t) mod 97\n"
            "- Else: s = (s + 11) mod 97\n"
            "What is the final value of s after step t = 50? Output FINAL_ANSWER: <integer>."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "69"},
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="reason_knights_5agent",
        suite="reasoning",
        title="5-Agent Knights & Knaves",
        prompt=(
            "Each of A, B, C, D, E is either a Knight (always tells the truth) or a Knave (always lies):\n"
            "- A says: 'B and C are the same type.'\n"
            "- B says: 'A is a knave.'\n"
            "- C says: 'D is a knight.'\n"
            "- D says: 'E is a knave.'\n"
            "- E says: 'B is a knight or D is a knight.'\n"
            "List the knights in alphabetical order concatenated with no spaces (e.g. ACE). "
            "Output FINAL_ANSWER: <letters>."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "BE", "case_insensitive": True},
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="reason_markov_absorption",
        suite="reasoning",
        title="Markov Chain Expected Steps to Absorption",
        prompt=(
            "A Markov chain has states {0, 1, 2} where state 2 is absorbing. Each step takes 1 unit of time:\n"
            "- From state 0: stay at 0 with prob 1/2, move to 1 with prob 1/2.\n"
            "- From state 1: move to 0 with prob 3/5, move to 2 with prob 2/5.\n"
            "Starting from state 0, what is the expected number of steps to reach state 2? "
            "Express as a reduced fraction p/q (e.g., 7/3). Output FINAL_ANSWER: p/q."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "15/2"},
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="reason_nim_grundy",
        suite="reasoning",
        title="4-Pile Nim Grundy Value",
        prompt=(
            "In standard normal-play Nim with pile sizes (7, 11, 13, 18), compute the Sprague-Grundy "
            "value (XOR sum) of the position. Output FINAL_ANSWER: <integer>."
        ),
        system_prompt=REASONING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="final_answer",
        grader_config={"expected": "19"},
        profiles=("daily", "full"),
    ),
)
