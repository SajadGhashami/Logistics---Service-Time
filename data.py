"""CSV input and reproducible synthetic appointment records."""

import csv
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .files import atomic_text

CATEGORIES = ("diagnostic", "tune_up", "part_swap")
INPUT_COLUMNS = (
    "appointment_date", "start_hour", "repair_kind", "item_count", "materials_ready"
)
TARGET_COLUMN = "duration_minutes"
OBSERVATION_COLUMN = "observed_date"


@dataclass(frozen=True)
class Appointment:
    day: date
    start_hour: int
    repair_kind: str
    item_count: int
    materials_ready: bool
    duration_minutes: float | None = None
    observed_date: date | None = None

    @property
    def label_day(self) -> date:
        return self.observed_date or self.day

    def input_values(self) -> tuple:
        return (
            self.day.isoformat(), self.start_hour, self.repair_kind,
            self.item_count, int(self.materials_ready),
        )


def read_appointments(path: Path, *, require_duration: bool) -> list[Appointment]:
    required_columns = {*INPUT_COLUMNS}
    if require_duration:
        required_columns.add(TARGET_COLUMN)

    appointments = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        missing = required_columns.difference(columns)
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        if len(columns) != len(set(columns)):
            raise ValueError("duplicate CSV column names")

        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("row has a different number of fields than the header")
                day = date.fromisoformat(row["appointment_date"])
                if day.isoformat() != row["appointment_date"]:
                    raise ValueError("appointment_date must use YYYY-MM-DD")
                hour = int(row["start_hour"])
                category = row["repair_kind"]
                count = int(row["item_count"])
                ready = row["materials_ready"]
                if not 0 <= hour <= 23:
                    raise ValueError("start_hour must be between 0 and 23")
                if category not in CATEGORIES:
                    raise ValueError("repair_kind is not a supported category")
                if count < 1:
                    raise ValueError("item_count must be a positive integer")
                if ready not in ("0", "1"):
                    raise ValueError("materials_ready must be 0 or 1")
                duration = float(row[TARGET_COLUMN]) if require_duration else None
                if duration is not None and (not math.isfinite(duration) or duration <= 0):
                    raise ValueError("duration_minutes must be finite and positive")
                observed = None
                if require_duration and OBSERVATION_COLUMN in columns:
                    observed = date.fromisoformat(row[OBSERVATION_COLUMN])
                    if observed.isoformat() != row[OBSERVATION_COLUMN] or observed < day:
                        raise ValueError("observed_date must use YYYY-MM-DD and be on or after appointment_date")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}, line {reader.line_num}: {error}") from error

            appointments.append(Appointment(day, hour, category, count, ready == "1", duration, observed))

    if not appointments:
        raise ValueError(f"{path.name} has no appointments")
    return appointments


def synthetic_appointments(seed: int = 42) -> list[Appointment]:
    randomizer = random.Random(seed)
    appointments = []
    typical_minutes = {"diagnostic": 16, "tune_up": 24, "part_swap": 33}
    for offset in range(84):
        day = date(2025, 1, 6) + timedelta(days=offset)
        for _ in range(10):
            hour = randomizer.randint(8, 17)
            category = randomizer.choice(CATEGORIES)
            count = randomizer.choices([1, 2, 3, 4], weights=[6, 4, 2, 1])[0]
            ready = randomizer.random() < 0.75
            duration = typical_minutes[category] * math.exp(
                0.27 * math.log(count)
                + 0.22 * (not ready)
                + 0.018 * (hour - 12)
                + 0.10 * (day.weekday() >= 5)
                + randomizer.gauss(0, 0.13)
            )
            appointments.append(Appointment(day, hour, category, count, ready, round(duration, 2)))
    return appointments


def write_appointments(path: Path, appointments: list[Appointment]) -> None:
    with atomic_text(path) as stream:
        writer = csv.writer(stream)
        writer.writerow((*INPUT_COLUMNS, TARGET_COLUMN, OBSERVATION_COLUMN))
        writer.writerows(
            (*row.input_values(), row.duration_minutes, row.label_day.isoformat())
            for row in appointments
        )
