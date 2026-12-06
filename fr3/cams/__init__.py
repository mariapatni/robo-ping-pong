"""Camera checks for the FR3 rig: do the two USB cameras behave the way the sim assumes?

    .venv/bin/python -m fr3.cams.check --fake                       dry run, no camera opened
    .venv/bin/python -m fr3.cams.check --cams "Name A" "Name B"     real cameras, opened by name only

See check.py for the tests and marks.py for the pass marks and where each comes from.
"""
