# Air Traffic Control EEG

A single-channel EEG device that detects attention lapses in real time, running entirely on an Arduino UNO R4 Minima. Designed for jobs requiring constant vigilance, like air traffic control. After a short personal calibration, it tracks an attention score and raises an alert (the LED lights up and a buzzer beeps) when the score stays low for 5 seconds.

![Setup](images/setup.jpg)

## Output

Guided calibration in the Serial Monitor:

![Calibration](images/calibration.png)

Live attention score while monitoring:

![Attention score](images/attention.png)

## Hardware

- Arduino UNO R4 Minima
- Upside Down Labs BioAmp EXG Pill
- 3 gel electrodes + electrode cable
- USB cable and a laptop running on battery
- Buzzer

**Electrodes:** IN+ on the left forehead (about 2 cm above the middle of the eyebrow), IN− on the bony bump behind the left ear, REF behind the right ear.

**Wiring:** BioAmp VCC → 5V, GND → GND, OUT → A0. Buzzer: + to pin 8, − to GND.
