"""Deterministic telemetry for development without hardware or a sibling checkout."""
from math import sin


class SimulatedSpeeduino:
    def read(self, seconds):
        load = (1 + sin(seconds / 4)) / 2
        coolant = round(87 + 4 * sin(seconds / 15))
        phase = seconds % 16
        test = phase < 2
        return dict(speed=round(24 + 96 * load), rpm=round(900 + 5000 * load),
                    coolant=coolant, analog_temp=coolant, digital_temp=coolant + 4,
                    throttle=round(8 + 82 * load), fuel=68,
                    left_turn=phase < 6 or phase >= 12,
                    right_turn=test or 6 <= phase < 10 or phase >= 12,
                    low_beam=phase < 6 or phase >= 12, high_beam=test or 6 <= phase < 12,
                    battery_warning=test or 10 <= phase < 12, oil_warning=test or phase >= 14)
