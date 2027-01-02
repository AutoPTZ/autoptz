# Comparing tracking controls

This compares documented controls. No vendor camera was benchmarked against AutoPTZ.

| System | What the operator can set | Practical takeaway |
| --- | --- | --- |
| [Panasonic AW-SF100 manual, p. 99](https://eww.pass.panasonic.co.jp/pro-av/support/content/download/DEF/soft/man/AW-SF100_operating_manual_en.pdf#page=99) | Tracking sensitivity, a region where movement pauses, an automatic start region and behavior after losing a subject. | Keep the decision to acquire a person separate from deciding when to move. A hold zone should never silently select a different person. |
| [PTZOptics Move 4K firmware history](https://docs.ptzoptics.com/docs/cameras/move-4k/firmware/changelog/) | Depending on firmware, target selection, composition, sensitivity and shot size or dynamic zoom are separate choices. | Explain which person is selected independently of the shot and zoom. Check camera firmware before relying on a specific feature. |
| [AutoPTZ](../live-cameras.md#what-the-shapes-mean) | Select the person or group, choose a body region, then control the crop and motor separately. Hybrid combines them into one output. | Make both movement thresholds visible. Compare the clean output with the monitor when checking where the crop can move. |

Use only one automatic motor controller during comparisons. Two controllers responding to the same person can send competing commands. Keep the source, subject path, focal length and lighting consistent. Record the first visible movement, overshoot, time to settle, clipping and identity switches on a crossing. Repeat with an occlusion and a walk to the picture edge. Sender fps alone cannot answer these questions.
