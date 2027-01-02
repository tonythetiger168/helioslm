# Helios Robotics OS — ESP32 edge (simulation only)

![Proposed edge architecture](esp32-architecture.svg)

P0 cleanbot first; common contract for the five platform profiles. AIOS is the canonical Python source; platform copies are identical snapshots pending packaging. S3 is the proposed primary controller, P4 optional vision/localization coprocessor, C6 wireless companion. Basic fixture routes vision/localization roles to S3 (no claim of actual SLAM throughput). All three use 40 nm per official product-overview sources below. P4 has no built-in radio. Proposed roles are not claims about implemented agents; GPS/RTK needs an external receiver, and real sensors and actuators require a validated board design.

| Chip | Official reference (photos / datasheets via vendor documentation) |
| --- | --- |
| S3 | [Development-board photos](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32s3/esp32-s3-devkitc-1/) · [Design guide](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32s3/product-overview.html) |
| P4 | [Development-board reference](https://docs.espressif.com/projects/esp-board-manager/en/latest/references/boards/esp32_p4_function_ev_board.html) · [Design guide](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32p4/product-overview.html) |
| C6 | [Development-board photos](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32c6/esp32-c6-devkitc-1/user_guide.html) · [Design guide](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32c6/product-overview.html) |

P0: role selection and one current healthy heartbeat per required board per simulator tick. Missing, replayed, duplicate, wrong-schema or unhealthy receipt latches stop; advanced configuration requires P4. Heartbeats are trusted in-process fixtures, not authenticated network packets. No radio, GPIO, physical actuation, flash or deployment. C gate smoke operates on prevalidated board bits, not a wire parser.

P1: ESP-IDF three-target CI build (pending SDK availability); define versioned authenticated wired transport and independently test clock/sequence/reboot/timeout, watchdog, and hardware-enable interlock. P2: cleanbot HIL with motor power physically isolated, calibration, signed firmware and fault injection; only after independent safety review consider physical actuation. Drone and EV remain simulation only.

Host test: `python -m unittest discover -s tests -p test_esp32_edge.py -v`. AIOS firmware host test: `cc -std=c11 -Wall -Wextra -Werror firmware/esp32/test_gate.c -o /tmp/helios-gate && /tmp/helios-gate`. ESP-IDF build only, once SDK installed: from firmware/esp32, run `idf.py -B build-s3 -D IDF_TARGET=esp32s3 build`; repeat with esp32p4 and esp32c6 and separate build dirs. Do not flash yet.
