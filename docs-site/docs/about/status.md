---
description: What has been measured, what has not, and why it is not built on an NVR.
---

# Status

Sign-in, reading Ring history and downloading clips have been used with one live account (December 2026). The numbers below are from a few local clips and public photos. Treat them as a first indication.

- Speed, on the processor of a busy shared server: a 94 second clip took 7 to 22 s, a short one 2 to 4 s. The worker used about 1.3 GB of memory and the API about 0.3 GB. No graphics memory is used by default.
- Cars: naming the housekeeper's car once found it in both copies of the one clip available and in none of three other clips, including a night clip with another truck. The closest other vehicle scored 0.68 similarity against a floor of 0.70, the right car 0.73 or more. **The margin is thin** until you add more examples.
- Bears: the object detector called 7 of 10 raccoon photos a bear, so a second check was added. It scored the raccoons 0.02 or less except one at 0.48, and bears 0.25 to 0.98. So some false and some missed bear alerts can happen.
- Snow: 8 of 10 snow photos passed.
- The bear, snow and accident test clips were made from public photos. They are not real Ring footage.
- **Not measured yet:** long-running use, how well vision models judge clips, and wildlife, snow and accidents on real Ring footage.

## Why not Frigate

[Frigate](https://frigate.video) is a good recorder, but it needs a continuous video stream. A Ring camera sends event clips to Ring's cloud. The ring-mqtt project, which can turn Ring cameras into streams, says continuous streaming ["is not a supported use case"](https://github.com/tsightler/ring-mqtt/wiki), including with NVR tools like Frigate. OpenRingDetector works on the clips instead. It takes three ideas from Frigate: review items, known names, and keeping footage by importance.
