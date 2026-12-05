import json
import sys

import olmo_eval.evals.suites  # noqa: F401
import olmo_eval.evals.tasks  # noqa: F401
from olmo_eval.common.configs import expand_tasks
from olmo_eval.evals.tasks.common import get_task

rep = {}
for spec in json.loads(sys.argv[1]):
    for name in expand_tasks([spec]):
        try:
            task = get_task(name)
            kinds, n = set(), 0
            for inst in task.instances:
                req = task.format_request(inst)
                kinds.add(str(req.request_type))
                n += 1
                if n >= 5:
                    break
            rep[name] = {"kinds": sorted(kinds), "ok": True}
        except Exception as e:
            rep[name] = {"error": repr(e)[:300], "ok": False}
print(json.dumps(rep))
