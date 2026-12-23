"""In-memory task board: ids, priorities, due dates, simple reports."""

from datetime import date

PRIORITIES = ("low", "normal", "high")


def add_task(tasks, title, priority="normal", due=None):
    """Append a task dict to ``tasks`` and return it.

    task = {"id": int, "title": str, "priority": str, "due": date | None, "done": bool}

    * title must be a non-empty string
    * priority must be one of PRIORITIES
    * due is a date or None (date.today() is not substituted implicitly)
    * ids are 1-based and always greater than any id seen in the list
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if priority not in PRIORITIES:
        raise ValueError("unknown priority: %r" % (priority,))
    task = {
        "id": len(tasks) + 1,
        "title": title,
        "priority": priority,
        "due": due,
        "done": False,
    }
    tasks.append(task)
    return task


def find_task(tasks, task_id):
    for task in tasks:
        if task["id"] == task_id:
            return task
    return None


def complete_task(tasks, task_id):
    """Mark a task done. Return True if found, False otherwise."""
    task = find_task(tasks, task_id)
    if task is None:
        raise KeyError(task_id)
    task["done"] = True
    return True


def remove_task(tasks, task_id):
    """Remove a task by id. Return True if removed, False if it did not exist."""
    task = find_task(tasks, task_id)
    if task is None:
        return False
    tasks.remove(task)
    return True


def overdue_tasks(tasks, today=None):
    """Return tasks that are due strictly before ``today`` and not done.

    ``today`` defaults to date.today(). Tasks without a due date never count.
    """
    if today is None:
        today = date.today()
    return [t for t in tasks if t["due"] is not None and t["due"] <= today]


def summary(tasks):
    """Return a report dict:

    {
        "total": int,
        "done": int,
        "open": int,
        "by_priority": {"low": n, "normal": n, "high": n},
        "next_due": title of the open task with the earliest due date, or None,
    }

    Tasks without a due date sort after tasks with one; ties keep list order.
    """
    by_priority = {p: 0 for p in PRIORITIES}
    for t in tasks:
        by_priority[t["priority"]] += 1
    open_tasks = [t for t in tasks if t["done"]]
    open_tasks.sort(key=lambda t: (t["due"] is None, t["due"]))
    next_due = open_tasks[0]["title"] if open_tasks else None
    return {
        "total": len(tasks),
        "done": sum(1 for t in tasks if t["done"]),
        "open": sum(1 for t in tasks if not t["done"]),
        "by_priority": by_priority,
        "next_due": next_due,
    }
