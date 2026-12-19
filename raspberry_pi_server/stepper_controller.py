"""Carousel stepper control, calibration, and simulation support.

The controller is safe to import on a laptop.  Raspberry Pi GPIO is optional;
when it is unavailable the same API runs in simulation mode so the client GUI
can be developed and exercised without hardware.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from typing import Callable, Dict, Optional


class StepperController:
    """Open loop carousel controller with explicit arm/bin calibration."""

    BIN_NAMES = ("A", "B", "C", "D", "E")
    ARM_NUMBERS = tuple(range(1, 10))
    DEFAULT_BIN_STEPS = {"A": 0, "B": 9677, "C": 22644, "D": 35664, "E": 47804}

    def __init__(
        self,
        calibration_file: Optional[str] = None,
        full_revolution_steps: int = 57804,
        dir_pin: int = 27,
        step_pin: int = 17,
        enable_pin: int = 22,
        step_delay_min: float = 0.00012,
        step_delay_max: float = 0.00065,
    ) -> None:
        self.calibration_file = calibration_file or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "calibration.json"
        )
        self.full_revolution_steps = max(1, int(full_revolution_steps))
        self.steps_per_arm = self.full_revolution_steps // len(self.ARM_NUMBERS)
        self.dir_pin = dir_pin
        self.step_pin = step_pin
        self.enable_pin = enable_pin
        self.step_delay_min = float(step_delay_min)
        self.step_delay_max = float(step_delay_max)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._gpio = None
        self.hardware_available = False
        self.current_step = 0
        self.current_arm = 1
        self.current_bin = "A"
        self.last_error = ""
        self.calibrated_positions: Dict[int, Dict[str, int]] = {}

        self._init_gpio()
        self._load()

    def _init_gpio(self) -> None:
        try:
            import RPi.GPIO as GPIO  # type: ignore

            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(self.dir_pin, GPIO.OUT)
            GPIO.setup(self.step_pin, GPIO.OUT)
            GPIO.setup(self.enable_pin, GPIO.OUT)
            GPIO.output(self.enable_pin, GPIO.LOW)
            self._gpio = GPIO
            self.hardware_available = True
        except Exception as exc:
            self.last_error = f"GPIO simulation mode: {exc}"

    @staticmethod
    def _normalise_bin(value: object) -> str:
        text = str(value or "").strip().upper().replace("CLASS ", "")
        if text not in StepperController.BIN_NAMES:
            raise ValueError(f"Bin must be one of A, B, C, D, E; got {value!r}")
        return text

    @classmethod
    def _normalise_arm(cls, value: object) -> int:
        arm = int(value)
        if arm not in cls.ARM_NUMBERS:
            raise ValueError(f"Arm must be between 1 and 9; got {value!r}")
        return arm

    def _load(self) -> None:
        if not os.path.exists(self.calibration_file):
            return
        try:
            with open(self.calibration_file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            raw = data.get("calibrated_positions", {})
            self.calibrated_positions = {
                self._normalise_arm(arm): {
                    self._normalise_bin(bin_name): int(steps)
                    for bin_name, steps in classes.items()
                }
                for arm, classes in raw.items()
            }
            self.current_step = int(data.get("current_step", data.get("last_step_pos", 0)))
            self.current_arm = int(data.get("current_arm", 1))
            self.current_bin = self._normalise_bin(data.get("current_bin", "A"))
        except Exception as exc:
            self.last_error = f"Calibration load failed: {exc}"

    def _save(self) -> None:
        payload = {
            "version": 1,
            "full_revolution_steps": self.full_revolution_steps,
            "calibrated_positions": {
                str(arm): values for arm, values in sorted(self.calibrated_positions.items())
            },
            "current_step": self.current_step,
            "last_step_pos": self.current_step,
            "current_arm": self.current_arm,
            "current_bin": self.current_bin,
        }
        directory = os.path.dirname(self.calibration_file) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix="calibration-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(temp_path, self.calibration_file)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def _fallback_target(self, bin_name: str, arm: int) -> int:
        return (self.DEFAULT_BIN_STEPS[bin_name] + (arm - 1) * self.steps_per_arm) % self.full_revolution_steps

    def target_steps(self, bin_name: object, arm: object = 1) -> Dict[str, object]:
        bin_code = self._normalise_bin(bin_name)
        arm_num = self._normalise_arm(arm)
        saved = self.calibrated_positions.get(arm_num, {}).get(bin_code)
        return {
            "arm": arm_num,
            "bin": bin_code,
            "steps": int(saved if saved is not None else self._fallback_target(bin_code, arm_num)),
            "calibrated": saved is not None,
        }

    def move_steps(self, steps: int, clockwise: bool = True, update: Optional[Callable[[str], None]] = None) -> int:
        count = abs(int(steps))
        if count == 0:
            return 0
        self._stop_event.clear()
        if self._gpio is not None:
            self._gpio.output(self.dir_pin, self._gpio.HIGH if clockwise else self._gpio.LOW)
            time.sleep(0.002)
        ramp_steps = min(max(1, int(count * 0.15)), 1000)
        moved = 0
        for index in range(count):
            if self._stop_event.is_set():
                break
            if index < ramp_steps:
                delay = self.step_delay_max - ((self.step_delay_max - self.step_delay_min) * index / ramp_steps)
            elif index >= count - ramp_steps:
                remaining = count - index
                delay = self.step_delay_max - ((self.step_delay_max - self.step_delay_min) * remaining / ramp_steps)
            else:
                delay = self.step_delay_min
            if self._gpio is not None:
                self._gpio.output(self.step_pin, self._gpio.HIGH)
                time.sleep(delay)
                self._gpio.output(self.step_pin, self._gpio.LOW)
                time.sleep(delay)
            moved += 1
            if update and (index == 0 or index + 1 == count or (index + 1) % max(1, count // 10) == 0):
                update(f"Stepper {index + 1}/{count} steps")
        return moved

    def rotate_to(self, target_steps: int, update: Optional[Callable[[str], None]] = None) -> Dict[str, object]:
        with self._lock:
            target = int(target_steps) % self.full_revolution_steps
            delta = target - (self.current_step % self.full_revolution_steps)
            clockwise_steps = delta % self.full_revolution_steps
            counterclockwise_steps = (-delta) % self.full_revolution_steps
            clockwise = clockwise_steps <= counterclockwise_steps
            distance = min(clockwise_steps, counterclockwise_steps)
            direction = "CW" if clockwise else "CCW"
            if update:
                update(f"Stepper → {target} ({distance} steps {direction})")
            moved = self.move_steps(distance, clockwise=clockwise, update=update)
            if not self._stop_event.is_set():
                self.current_step = target
            return {
                "target_steps": target,
                "moved_steps": moved,
                "direction": direction,
                "stopped": self._stop_event.is_set(),
                "current_step": self.current_step,
            }

    def rotate_bin_to_arm(
        self,
        bin_name: object,
        arm: object = 1,
        update: Optional[Callable[[str], None]] = None,
        require_calibrated: bool = False,
    ) -> Dict[str, object]:
        target = self.target_steps(bin_name, arm)
        if require_calibrated and not target["calibrated"]:
            raise ValueError(
                f"Arm #{target['arm']} / Class {target['bin']} has no saved calibration"
            )
        result = self.rotate_to(int(target["steps"]), update=update)
        self.current_arm = int(target["arm"])
        self.current_bin = str(target["bin"])
        result.update({
            "arm": self.current_arm,
            "bin": self.current_bin,
            "calibrated": target["calibrated"],
            "position_source": "calibrated" if target["calibrated"] else "estimated",
        })
        self._save()
        return result

    def return_to_bin(self, bin_name: object, arm: object = 1, update: Optional[Callable[[str], None]] = None) -> Dict[str, object]:
        """Return to a recorded Arm × Bin position.

        Explicit return commands require a saved calibration entry so the
        caller never mistakes an estimated fallback position for an exact
        recorded location.
        """
        bin_code = self._normalise_bin(bin_name)
        arm_num = self._normalise_arm(arm)
        target = self.target_steps(bin_code, arm_num)
        if not target["calibrated"]:
            raise ValueError(f"Arm #{arm_num} / Class {bin_code} has no saved calibration")
        return self.rotate_bin_to_arm(
            bin_code,
            arm_num,
            update=update,
            require_calibrated=True,
        )

    def return_to_class_a(self, arm: object = 1, update: Optional[Callable[[str], None]] = None) -> Dict[str, object]:
        """Return the selected arm to its recorded Class A position."""
        return self.return_to_bin("A", arm=arm, update=update)

    def jog(self, delta_steps: int, update: Optional[Callable[[str], None]] = None) -> Dict[str, object]:
        with self._lock:
            delta = int(delta_steps)
            moved = self.move_steps(abs(delta), clockwise=delta >= 0, update=update)
            if not self._stop_event.is_set():
                self.current_step += delta
                self.current_step %= self.full_revolution_steps
            return {"delta_steps": delta, "moved_steps": moved, "current_step": self.current_step, "stopped": self._stop_event.is_set()}

    def calibrate_current(self, bin_name: object, arm: object = 1, save: bool = True) -> Dict[str, object]:
        with self._lock:
            bin_code = self._normalise_bin(bin_name)
            arm_num = self._normalise_arm(arm)
            self.calibrated_positions.setdefault(arm_num, {})[bin_code] = int(self.current_step)
            self.current_arm = arm_num
            self.current_bin = bin_code
            if save:
                self._save()
            return {"arm": arm_num, "bin": bin_code, "steps": self.current_step, "saved": save}

    def set_home(self, arm: object = 1, bin_name: object = "A") -> Dict[str, object]:
        with self._lock:
            arm_num = self._normalise_arm(arm)
            bin_code = self._normalise_bin(bin_name)
            self.current_step = 0
            self.current_arm = arm_num
            self.current_bin = bin_code
            self.calibrated_positions.setdefault(arm_num, {})[bin_code] = 0
            self._save()
            return {"arm": arm_num, "bin": bin_code, "steps": 0, "saved": True}

    def stop(self) -> Dict[str, object]:
        self._stop_event.set()
        return {"stopped": True, "current_step": self.current_step}

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "hardware_available": self.hardware_available,
                "mode": "hardware" if self.hardware_available else "simulation",
                "current_step": self.current_step,
                "current_arm": self.current_arm,
                "current_bin": self.current_bin,
                "full_revolution_steps": self.full_revolution_steps,
                "steps_per_arm": self.steps_per_arm,
                "calibrated_positions": {
                    str(arm): dict(values) for arm, values in sorted(self.calibrated_positions.items())
                },
                "calibration_file": self.calibration_file,
                "last_error": self.last_error,
            }

    def close(self) -> None:
        self.stop()
        if self._gpio is not None:
            try:
                self._gpio.output(self.enable_pin, self._gpio.HIGH)
                self._gpio.cleanup([self.dir_pin, self.step_pin, self.enable_pin])
            except Exception:
                pass
